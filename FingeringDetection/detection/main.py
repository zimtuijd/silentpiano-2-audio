"""
MediaPipe-based video processing and hand landmark extraction
"""
import json
import os
import pickle
import time as timemodule

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image
from tqdm.auto import tqdm
from tqdm import tqdm

from .floatinghands import (
    handclass,
    modelskeleton,
    depthlist,
    faultyframes,
    detectfloatingframes,
    draw_keyboard_on_image,
    draw_landmarks_and_floatedness_on_image,
    generatekeyboard,
)

from .keyboard_detector import (
    CropConfig,
    crop_frame,
    detect_padded_keyboard_bbox,
    map_hand_landmarks_to_full_frame,
)

# Paths
_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAND_LANDMARKER_PATH = os.path.join(_FINGERING_DIR, "hand_landmarker.task")
KEYBOARD_COORDINATE_PATH = os.path.join(_FINGERING_DIR, "keyboardcoordinateinfo.pkl")

base_options = python.BaseOptions(model_asset_path=HAND_LANDMARKER_PATH)
min_hand_detection_confidence = 0.85
min_hand_presence_confidence = 0.8
min_tracking_confidence = 0.5
VisionRunningMode = mp.tasks.vision.RunningMode

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=min_hand_detection_confidence,
    min_hand_presence_confidence=min_hand_presence_confidence,
    min_tracking_confidence=min_tracking_confidence,
)
detector = vision.HandLandmarker.create_from_options(options)

filepath = os.path.join(
    os.path.expanduser("~"), "ASDF", "PianoVAM", "FingeringDetection", "videocapture"
)  # Home directory


def datagenerate(videoname):
    start = timemodule.time()
    video_basename = os.path.basename(videoname)
    video_stem, _ = os.path.splitext(video_basename)
    video_input_path = (
        videoname
        if os.path.isabs(videoname) or os.path.exists(videoname)
        else os.path.join(filepath, video_basename)
    )

    video = cv2.VideoCapture(video_input_path)
    if not video.isOpened():
        raise RuntimeError(f"Could not open video: {filepath}")
        

    width = video.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = video.get(cv2.CAP_PROP_FRAME_HEIGHT)

    ratio = height / width
    suffix = (
        f"{min_hand_detection_confidence*100}"
        f"{min_hand_presence_confidence*100}"
        f"{min_tracking_confidence*100}"
    )
    dirname = os.path.join(
        filepath, 
        f"{video_stem}_{suffix}"
        )

    frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_rate = video.get(cv2.CAP_PROP_FPS) or 30.0
    keyboard = None
    if os.path.exists(KEYBOARD_COORDINATE_PATH):
        with open(KEYBOARD_COORDINATE_PATH, "rb") as f:
            keyboardcoordinateinfo = pickle.load(f)
        video_key = video_stem
        if video_key in keyboardcoordinateinfo:
            kb_info = keyboardcoordinateinfo[video_key]
            keyboard = generatekeyboard(
                lu=kb_info[0],
                ru=kb_info[1],
                ld=kb_info[2],
                rd=kb_info[3],
                blackratio=kb_info[4],
                ldistortion=kb_info[5],
                rdistortion=kb_info[6],
                cdistortion=kb_info[7],
            )
    if not os.path.exists(dirname):
        os.makedirs(dirname)

    for file in os.scandir(dirname):
        os.remove(file.path)

    count = 0
    pbar = tqdm(total=frame_count)

    print(f"videoname: {videoname}, dirname: {dirname}")

    while video.isOpened():
        for _ in tqdm(range(frame_count), desc="Generating Frame images from video..."):
            if count < frame_count:
                ret, image = video.read()
                if not ret or image is None:
                    count = frame_count
                    break
                cv2.imwrite(os.path.join(dirname, f"frame{count}.jpg"), image)
                count += 1
                pbar.update(1)
                del ret, image
        if count >= frame_count:
            break
    pbar.close()

    video.release()

    # STEP 3: Load the input image.
    file_list = [
        f for f in os.listdir(dirname)
        if f.endswith(".jpg") and f.startswith("frame") and "_annotated" not in f
    ]
    file_count = len(file_list)

    crop_config = CropConfig(
        pad_top_ratio=0.75,
        pad_bottom_ratio=0.15,
        pad_left_ratio=0.05,
        pad_right_ratio=0.05,
    )

    nohandframelist = []
    handlist = []
    handtypelist = []
    tempimglist = []
    handskeleton_data = {}

    pbar2 = tqdm(total=file_count, desc="Generating hand information from framewise images...")
    frame = 0
    with vision.HandLandmarker.create_from_options(options) as detector:
        for _ in range(file_count):
            with Image.open(os.path.join(dirname, f"frame{frame}.jpg")) as img:
                img_np = np.array(img)
                frame_shape = img_np.shape

                # Detect padded keyboard bbox (falls back to full frame if not found)
                bbox = detect_padded_keyboard_bbox(
                    img_np,
                    detector_fn=None,
                    config=crop_config,
                    use_heuristic_fallback=True,
                )
                crop_np = np.ascontiguousarray(crop_frame(img_np, bbox))

                # Run MediaPipe HandLandmarker on the cropped region
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_np)
                timestamp_ms = int(frame * (1000 / frame_rate))
                detection_result = detector.detect_for_video(image, timestamp_ms=timestamp_ms)
                tempimglist.append(detection_result)

                if len(detection_result.handedness) == 0:
                    nohandframelist.append(frame)

                frame_entry = {"Left": None, "Right": None}

                # Map crop-relative landmarks back to full-frame [0, 1] space
                for j in range(len(detection_result.handedness)):
                    hand_label = detection_result.handedness[j][0].category_name
                    mapped_xyz = map_hand_landmarks_to_full_frame(
                        detection_result.hand_landmarks[j],
                        bbox=bbox,
                        frame_shape=frame_shape,
                    )

                    if hand_label in frame_entry:
                        frame_entry[hand_label] = mapped_xyz

                    # Update landmarks in-place to full-frame [0, 1] before [-1, 1] legacy rescaling
                    for idx, finger_landmark in enumerate(detection_result.hand_landmarks[j]):
                        full_x, full_y, full_z = mapped_xyz[idx]
                        finger_landmark.x = full_x * 2 - 1  # [0, 1] -> [-1, 1]
                        finger_landmark.y = full_y * 2 - 1  # [0, 1] -> [-1, 1]
                        finger_landmark.z = full_z

                handskeleton_data[str(frame)] = frame_entry

                handsinfo = [
                    handclass(
                        handtype=detection_result.handedness[j][0].category_name,
                        handlandmark=detection_result.hand_landmarks[j],
                        handframe=frame,
                    )
                    for j in range(len(detection_result.handedness))
                ]
                handlist.append(handsinfo)
                handtypelist.append([hand.handtype for hand in handsinfo])

                if keyboard is not None and frame == max(0, file_count - 100):
                    keyboard_image = draw_keyboard_on_image(img_np, keyboard)
                    cv2.imwrite(
                        os.path.join(dirname, "keyboard.jpg"),
                        cv2.cvtColor(keyboard_image, cv2.COLOR_BGR2RGB),
                    )

                pbar2.update(1)
                frame += 1
    pbar2.close()


    left_count = sum(1 for h in handlist for item in h if getattr(item, "handtype", None) == "Left")
    right_count = sum(1 for h in handlist for item in h if getattr(item, "handtype", None) == "Right")
    print(f"[DEBUG] frames={len(handlist)}, nohand={len(nohandframelist)}, Left={left_count}, Right={right_count}")
    lhmodel, rhmodel = modelskeleton(handlist)
    depthlist(handlist, lhmodel, rhmodel, ratio)

    faultyframe = faultyframes(handlist)
    pbar2.close()
    print("Calculating faulty frames...")
    floatingframes = detectfloatingframes(
        handlist, frame_count, faultyframe, lhmodel, rhmodel, ratio=ratio
    )

    floating_path = os.path.join(
        dirname,
        f"floatingframes_{video_stem}_{suffix}.pkl",
    )
    with open(floating_path, "wb") as f:
        pickle.dump(floatingframes, f)

    handlist_path = os.path.join(
        dirname,
        f"handlist_{video_stem}_{suffix}.pkl",
    )
    if os.path.exists(handlist_path):
        os.remove(handlist_path)
    with open(handlist_path, "wb") as f:
        pickle.dump(handlist, f)

    skeleton_json_path = os.path.join(
        dirname,
        f"handskeleton_{video_stem}_{suffix}.json",
    )
    with open(skeleton_json_path, "w", encoding="utf-8") as f:
        json.dump(handskeleton_data, f)

    print("Data generated and saved")
    print(f"faulty frames:{len(faultyframe)}, nohand frames:{len(nohandframelist)}")

    pbar3 = tqdm(total=file_count)
    frame = 0
    for _ in tqdm(range(file_count), desc="Generating new images with hand information..."):
        with Image.open(os.path.join(dirname, f"frame{frame}.jpg")) as img:
            img_np = np.array(img)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_np)
            detection_result = tempimglist[frame]

            new_file_name = f"frame_annotated{frame}.jpg"
            if frame in nohandframelist:
                new_file_name = new_file_name[:-4] + "_NoDetect.jpg"
            annotated_image = draw_landmarks_and_floatedness_on_image(
                image.numpy_view(), detection_result, frame, floatingframes
            )
            cv2.imwrite(
                os.path.join(dirname, new_file_name),
                cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB),
            )
        pbar3.update(1)
        frame += 1
    pbar3.close()

    print("Image generated and saved")
    datatime = timemodule.time()
    print(f"Data generation time: {datatime-start: .5f} sec")
    return skeleton_json_path


##############################
# datagenerate() ##############
##############################


def handdetokenizer(originaltokenlist, tokenhandinfo):
    noinfocounter = 0
    outputtoken = []
    for i in range(len(originaltokenlist)):
        if tokenhandinfo[i][-2] == "Right":
            for j in range(len(originaltokenlist[i])):
                if "Program" in originaltokenlist[i][j]:
                    originaltokenlist[i][j] = "Program_0"
        elif tokenhandinfo[i][-2] == "Left":
            for j in range(len(originaltokenlist[i])):
                if "Program" in originaltokenlist[i][j]:
                    originaltokenlist[i][j] = "Program_1"
        elif tokenhandinfo[i][-2] == "noinfo":
            for j in range(len(originaltokenlist[i])):
                if "Program" in originaltokenlist[i][j]:
                    originaltokenlist[i][j] = "Program_2"
                    noinfocounter += 1
    for token in originaltokenlist:
        for attribute in token:
            outputtoken.append(attribute)
    print(f"noinfocount: {noinfocounter}")
    return outputtoken