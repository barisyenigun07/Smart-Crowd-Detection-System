import os, shutil, subprocess, glob
import csv
import imageio.v3 as iio
from PIL import Image, ImageDraw, ImageFont
import numpy as np

def main():
    src_path = f"{os.getcwd()}/data/frames"
    res_path = f"{os.getcwd()}/data/results"
    detect_path = f'{os.getcwd()}/yolov5/detect.py'
    weights_path = f'{os.getcwd()}/yolov5/yolov5s.pt'
    csv_path = res_path + '/exp/predictions.csv'

    conf_thres = float(input("Enter the confidence threshold (default: 0.25): ") or 0.25)
    iou_thres = float(input("Enter the intersection over union threshold (default: 0.45): ") or 0.45)
    alert_level = int(input("Enter the custom alert level for person count (default: 18): ") or 18)
    img_size = int(input("Enter the image size (default: 640): ") or 640)
    duration = int(input("Enter the GIF frame duration in milliseconds (default: 200): ") or 200)
    loop = int(input("Enter the number of times the GIF should loop (0 for infinite, default: 0): ") or 0)


    if os.path.exists(res_path+"/exp"):
        shutil.rmtree(res_path+"/exp")

    #Update the Python path according to your device
    cmd = (
        f"/Library/Frameworks/Python.framework/Versions/3.8/bin/python3 {detect_path} "
        f"--weights {weights_path} --source {src_path} --save-csv --save-txt --conf-thres {conf_thres} --iou-thres {iou_thres} "
        f"--img-size {img_size} --classes 0 --project {res_path}"
    ).split(" ")

    print("Running YOLOv5 detection. Please wait...")

    subprocess.Popen(cmd).wait()

    frame_counts = {}

    with open(csv_path) as csvlist:
        x = csv.reader(csvlist)
        for line in x:
            frame = line[0]
            label = line[1]
            if label == "person":
                frame_counts[frame] = frame_counts.get(frame, 0) + 1

    annotated_images = []
    font_size = 32

    try:
        font = ImageFont.truetype(f"{os.getcwd()}/fonts/Noto_Sans/NotoSans-VariableFont_wdth,wght.ttf", font_size)
    except:
        font = ImageFont.load_default()

    limit_exceeded = 0

    for frame_path in sorted(glob.glob(res_path + "/exp/*.jpg")):
        frame_name = os.path.basename(frame_path)
        person_count = frame_counts.get(frame_name, 0)

        if person_count >= alert_level:
            limit_exceeded += 1

        img = Image.open(frame_path)
        draw = ImageDraw.Draw(img)
        text = f"People: {person_count}" if person_count < alert_level else f"ALERT: Limit Exceeded! People: {person_count}"
        text_position = (10, 10)
        text_color = (255, 0, 0) if person_count >= alert_level else (0, 255, 0)

        draw.text(text_position, text, fill=text_color, font=font)
        annotated_images.append(np.array(img))

    gif_path = f"{res_path}/resgif.gif"
    iio.imwrite(gif_path, annotated_images, duration=duration, loop=loop)
    print(f"GIF created at: {gif_path}")
    print(f"{limit_exceeded} times limit exceeded!")

if __name__ == "__main__":
    main()