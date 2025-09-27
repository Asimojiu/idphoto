#!/usr/bin/env python3
import argparse
import os
import io
from typing import Tuple, Optional
import numpy as np
import cv2
from PIL import Image
import rembg

TARGET_RATIO = 2/3  # width:height

def detect_face_bbox(bgr) -> Optional[Tuple[int,int,int,int]]:
    """Return x,y,w,h for the largest detected face, or None."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        return None
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda r: r[2]*r[3])
    return (x, y, w, h)

def compute_crop_rect(img_w:int, img_h:int, face:Optional[Tuple[int,int,int,int]], mode:str="auto"):
    """Compute a 2:3 crop rectangle. Returns (left, top, right, bottom)."""
    target_ratio = TARGET_RATIO
    crop_h = int(img_h * 0.9)
    crop_w = int(crop_h * target_ratio)
    if crop_w > img_w:
        crop_w = int(img_w * 0.9)
        crop_h = int(crop_w / target_ratio)

    cx = img_w * 0.5
    cy = img_h * 0.48  # a touch lower than exact centre

    if mode == "auto" and face is not None:
        fx, fy, fw, fh = face
        cx = fx + fw/2
        cy = fy + fh*0.9  # bias down to include shoulders

    left = int(max(0, min(img_w - crop_w, cx - crop_w/2)))
    top = int(max(0, min(img_h - crop_h, cy - crop_h/2)))
    right = left + crop_w
    bottom = top + crop_h
    return left, top, right, bottom

def remove_background_rembg(pil_img):
    """Remove background using rembg and return PIL image with white background."""
    # Remove background using rembg
    img_no_bg = rembg.remove(pil_img)
    
    # Create white background
    white_bg = Image.new("RGB", img_no_bg.size, (255, 255, 255))
    
    # Paste the subject on white background
    if img_no_bg.mode == "RGBA":
        white_bg.paste(img_no_bg, (0, 0), img_no_bg)
    else:
        white_bg.paste(img_no_bg, (0, 0))
    
    return white_bg

def save_jpeg_under_size(pil_img: Image.Image, out_path:str, max_mb:float=2.0, quality_start:int=92):
    """Save a JPEG adjusting quality to be <= max_mb."""
    max_bytes = max_mb * 1024 * 1024
    q = quality_start
    last_bytes = None
    last_buf = None
    while q >= 60:
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=q, optimize=True)
        if buf.tell() <= max_bytes:
            with open(out_path, "wb") as f:
                f.write(buf.getvalue())
            return
        last_bytes = buf.tell()
        last_buf = buf.getvalue()
        q -= 4
    if last_buf is not None:
        with open(out_path, "wb") as f:
            f.write(last_buf)

def bgr_to_pil(bgr) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

def main():
    ap = argparse.ArgumentParser(description="Crop image to 2:3 and whiten background for ID photos.")
    ap.add_argument("input", help="Path to source image")
    ap.add_argument("--out", default="out", help="Output directory")
    ap.add_argument("--sizes", nargs="+", default=["800x1200","600x900"], help="Output sizes WxH")
    ap.add_argument("--white-bg", dest="white_bg", action="store_true", default=True, help="Enable background whitening")
    ap.add_argument("--no-white-bg", dest="white_bg", action="store_false", help="Disable background whitening")
    ap.add_argument("--max-mb", type=float, default=2.0, help="Max JPEG size in MB")
    ap.add_argument("--crop-mode", choices=["auto","center"], default="auto", help="Cropping mode")
    ap.add_argument("--preview", action="store_true", help="Write a preview image showing the crop rectangle")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    bgr = cv2.imread(args.input)
    if bgr is None:
        raise SystemExit(f"Could not read image: {args.input}")

    H, W = bgr.shape[:2]
    face = detect_face_bbox(bgr) if args.crop_mode == "auto" else None
    left, top, right, bottom = compute_crop_rect(W, H, face, mode=args.crop_mode)

    cropped = bgr[top:bottom, left:right].copy()
    cropped_pil = bgr_to_pil(cropped)

    # Apply background removal if requested
    if args.white_bg:
        processed_pil = remove_background_rembg(cropped_pil)
    else:
        processed_pil = cropped_pil

    for size in args.sizes:
        try:
            w_str, h_str = size.lower().split("x")
            ow, oh = int(w_str), int(h_str)
        except Exception:
            raise SystemExit(f"Invalid size '{size}'. Use format WxH, e.g. 800x1200.")
        
        # Resize to target size
        resized = processed_pil.resize((ow, oh), Image.LANCZOS)
        out_path = os.path.join(args.out, f"ID_photo_{ow}x{oh}.jpg")
        save_jpeg_under_size(resized, out_path, max_mb=args.max_mb)

    if args.preview:
        prev = bgr.copy()
        cv2.rectangle(prev, (left, top), (right, bottom), (0,255,0), 3)
        if face is not None:
            x,y,w,h = face
            cv2.rectangle(prev, (x,y), (x+w, y+h), (255,0,0), 2)
        prev_out = os.path.join(args.out, "ID_photo_preview.jpg")
        cv2.imwrite(prev_out, prev)

    print(f"Done. Files are in: {os.path.abspath(args.out)}")

if __name__ == "__main__":
    main()
