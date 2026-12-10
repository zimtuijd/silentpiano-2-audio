# SSH command:
# ssh -J user@jump-host -L 5000:127.0.0.1:5000 user@remote-system

import os
import sys
import subprocess
import tempfile
import argparse
import numpy as np
import cv2
from pyhocon import ConfigFactory
from pathlib import Path
from flask import Flask, request, send_file, current_app
from FingeringDetection.detection.main import datagenerate, filepath
from prepare_pianovam import load_handskeleton_json, resample_frames, sanitize_pose


PYTHON_BIN = sys.executable
SERVER_AUDIO = "generated_audio.wav"
app = Flask(__name__)

# Similar to function used in prepare_pianovam.py
def handskeleton_json_to_pose_npy(
    json_path: Path,
    out_npy_path: Path,
    src_fps: float,
    dst_fps: float,
    joints_per_hand: int = 21,
) -> Path:
    pose_arr = load_handskeleton_json(Path(json_path), joints_per_hand=joints_per_hand)
    if pose_arr is None or len(pose_arr) == 0:
        raise ValueError(f"Could not extract frames from {json_path}")

    pose_arr = resample_frames(pose_arr, src_fps=src_fps, dst_fps=dst_fps)
    pose_arr = sanitize_pose(pose_arr, nan_fill=0.0)

    pose_arr = np.transpose(pose_arr, (0, 2, 1))[..., np.newaxis].astype(np.float32)

    out_npy_path = Path(out_npy_path)
    out_npy_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy_path, pose_arr)
    return out_npy_path


def run_inference(script_path, checkpoint_path, config_path, pose_path, output_audio_path):
    cmd = [
        PYTHON_BIN,
        script_path,
        "--checkpoint", checkpoint_path,
        "--config", config_path,
        "--pose", pose_path,
        "--output", output_audio_path
    ]

    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return result.stdout


@app.route('/generate-audio', methods=['POST'])
def generate_audio():
    script_path = current_app.config["SCRIPT_PATH"]
    checkpoint_path = current_app.config["CHECKPOINT_PATH"]
    config_path = current_app.config["CONFIG_PATH"]

    if 'video' not in request.files:
        return {"error": "No video file provided"}, 400
    
    video_file = request.files['video']
    
    # Create temporary files for processing
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_vid:
        video_path = temp_vid.name
        video_file.save(video_path)
        
    output_audio_path = video_path + "_generated.wav"
    
    try:
        # First, generate land handmarks given video (Handskeleton file)
        json_path = datagenerate(video_path)

        cap = cv2.VideoCapture(video_path)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        cap.release()

        cfg = ConfigFactory.parse_file(str(config_path))
        dst_fps = cfg.get_float("dataset.fps")

        pose_path = handskeleton_json_to_pose_npy(
            json_path=Path(json_path),
            out_npy_path=Path(json_path).with_suffix(".npy"),
            src_fps=src_fps,
            dst_fps=dst_fps,
        )
        if not os.path.exists(pose_path):
            return {"error": "Handskeleton file not created."}, 500

        run_inference(script_path, checkpoint_path, config_path, pose_path, output_audio_path)
        
        if not os.path.exists(output_audio_path):
            return {"error": "Inference finished, but output audio file was not created."}, 500

        return send_file(
            output_audio_path, 
            mimetype="audio/wav", 
            as_attachment=True, 
            download_name="generated_audio.wav"
        )
    except subprocess.CalledProcessError as e:
        # Sends Python traceback to clientside in case of error
        return {
            "error": "Inference script failed",
            "stderr": e.stderr
        }, 500
    finally:
        if os.path.exists(video_path):
            os.remove(video_path)


def main():
    parser = argparse.ArgumentParser(description="Serverside video-to-audio inference")
    
    parser.add_argument("-f", "--file", required=True, help="Python file running video-to-audio inference")
    parser.add_argument("-cp", "--checkpoint", required=True, help="Checkpoint file containing model (.pth.tar file)")
    parser.add_argument("-cnf", "--config", default="./config/pianovam.conf", help="Config file for inference (pianovam.conf)")
    parser.add_argument("-p", "--port", default="5000", help="Port of server (default=5000)")
    args = parser.parse_args()

    app.config["SCRIPT_PATH"] = args.file
    app.config["CHECKPOINT_PATH"] = args.checkpoint
    app.config["CONFIG_PATH"] = args.config

    # Run Flask app to listen on localhost
    app.run(host='127.0.0.1', port=args.port)        


if __name__ == '__main__':
    main()
    