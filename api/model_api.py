from fastapi import FastAPI, File, UploadFile
import os
import shutil
from model.unet_pixel_shuffle import get_unet
from model.deeplabv3 import get_deeplabv3
from model.lraspp import get_lraspp
from display_pred import model_pred_deeplabv3, model_pred_unet, model_pred_lraspp
import io
from fastapi.responses import StreamingResponse

app = FastAPI()


@app.post("/unet")
def unet_api(file: UploadFile = File(...)):
    """
    Endpoint to process an uploaded file with a U-Net model.
    """
    if not file.content_type.startswith("image/"):
        return {"error": "File must be an image."}

    with open(
        os.path.join("/home/duckq1u/Documents/DACN2/cache/", "cache.jpg"), "wb"
    ) as f:  # pyright: ignore
        shutil.copyfileobj(file.file, f)  # pyright: ignore

    model = get_unet(
        device="cuda:0",
        weight_path="/home/duckq1u/Documents/DACN2/api/weights/Unet_PixelShuffle/model_weights.pth",
    )  # Assuming weight_path is the file content

    # original_image = file.file.read()

    pred_img = model_pred_unet(
        model,
        image_path="/home/duckq1u/Documents/DACN2/cache/cache.jpg",
        device="cuda:0",
    )
    buf = io.BytesIO()
    pred_img.save(buf, format="JPEG")
    buf.seek(0)

    return StreamingResponse(buf, media_type="image/jpeg")


@app.post("/deeplabv3")
def deeplabv3_api(file: UploadFile = File(...)):
    """
    Endpoint to process an uploaded file with a U-Net model.
    """
    if not file.content_type.startswith("image/"):
        return {"error": "File must be an image."}

    with open(
        os.path.join("/home/duckq1u/Documents/DACN2/cache/", "cache.jpg"), "wb"
    ) as f:  # pyright: ignore
        shutil.copyfileobj(file.file, f)  # pyright: ignore

    model = get_deeplabv3(
        device="cuda:0",
        weight_path="/home/duckq1u/Documents/DACN2/api/weights/DeeplabV3/model_weights.pth",
    )  # Assuming weight_path is the file content

    # original_image = file.file.read()

    pred_img = model_pred_deeplabv3(
        model,
        image_path="/home/duckq1u/Documents/DACN2/cache/cache.jpg",
        device="cuda:0",
    )
    buf = io.BytesIO()
    pred_img.save(buf, format="JPEG")
    buf.seek(0)

    return StreamingResponse(buf, media_type="image/jpeg")


@app.post("/lraspp")
def lraspp_api(file: UploadFile = File(...)):
    """
    Endpoint to process an uploaded file with a U-Net model.
    """
    if not file.content_type.startswith("image/"):
        return {"error": "File must be an image."}

    with open(
        os.path.join("/home/duckq1u/Documents/DACN2/cache/", "cache.jpg"), "wb"
    ) as f:  # pyright: ignore
        shutil.copyfileobj(file.file, f)  # pyright: ignore

    model = get_lraspp(
        device="cuda:0",
        weight_path="/home/duckq1u/Documents/DACN2/api/weights/LRASPP/model_weights.pth",
    )  # Assuming weight_path is the file content

    # original_image = file.file.read()

    pred_img = model_pred_lraspp(
        model,
        image_path="/home/duckq1u/Documents/DACN2/cache/cache.jpg",
        device="cuda:0",
    )
    buf = io.BytesIO()
    pred_img.save(buf, format="JPEG")
    buf.seek(0)

    return StreamingResponse(buf, media_type="image/jpeg")
