# This file requires ffmpeg to be installed.

import subprocess
import requests
import json
import argparse
from pathlib import Path

SERVER_AUDIO = "generated_audio.wav"

def is_mp4_container(path: Path) -> bool:
    if not path.is_file():
        return False
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-of",
            "json",
            path,
        ],
        capture_output=True,
        text=True,
        check=False,
        )
    if result.returncode != 0:
        return False
    data = json.loads(result.stdout or "{}")
    format_names = data.get("format", {}).get("format_name", "")
    return "mp4" in format_names.split(",")


def client_inference(args):

    server_url = f"{args.server.rstrip('/')}/generate-audio"
    input_video = Path(args.input)
    if not is_mp4_container(input_video):
        raise ValueError("Input error: Input video is not an .mp4 file")

    output_video = args.output

    # Send video to remote Flask server and receive audio
    print("Uploading video and running remote video-to-audio inference...")
    with open(input_video, "rb") as f:
        response = requests.post(server_url, files={"video": f}, timeout=60000)

    if response.status_code == 200:
        with open(SERVER_AUDIO, "wb") as f:
            f.write(response.content)
        print("Audio received successfully.")
    else:
        raise RuntimeError(f"Server error ({response.status_code}): {response.text}")

    # Merge original video and new audio using FFmpeg
    # -c:v copy keeps original video quality without slow re-encoding
    # -map 0:v:0 takes video from first input; -map 1:a:0 takes audio from second input
    print("Merging video and audio...")
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-i", input_video,
        "-i", SERVER_AUDIO,
        "-c:v", "copy",
        "-c:a", "libmp3lame", # mp3 audio used, because aac doesn't work in vscode
        "-q:a", "2",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        output_video
    ]

    subprocess.run(ffmpeg_cmd, check=True)
    print(f"Done! Saved to {output_video}")


def main():
    parser = argparse.ArgumentParser(description="Clientside video-to-audio processing")
    parser.add_argument("-i", "--input", required=True, help="Input video (.mp4)")
    parser.add_argument("-o", "--output", default="out.mp4", help="Output video name (preferably .mp4)")
    parser.add_argument("-s", "--server", default="http://127.0.0.1:5000", help="URL + Port of server running server_inference.py (i.e. http://127.0.0.1:5000)")
    
    args = parser.parse_args()
    client_inference(args)


if __name__ == "__main__":
    main()