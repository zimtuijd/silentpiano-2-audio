# SSH command:
# ssh -J user@jump-host -L 5000:127.0.0.1:5000 user@remote-system

import os
import sys
import subprocess
import tempfile
import argparse
from flask import Flask, request, send_file, current_app
from FingeringDetection.detection.main import datagenerate, filepath

PYTHON_BIN = sys.executable
SERVER_AUDIO = "generated_audio.wav"
app = Flask(__name__)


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
        pose_path = datagenerate(video_path)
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
    