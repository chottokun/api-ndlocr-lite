import os
import io
import json
import base64
import binascii
import asyncio
import logging
from typing import Optional, Dict, Tuple
from PIL import Image
import PIL
import pydantic
from fastapi import Request, UploadFile, HTTPException
from starlette.requests import ClientDisconnect
from src.schemas.ocr import OCRRequest

logger = logging.getLogger(__name__)

# Security and resource limits
# These limits prevent DoS attacks via large files or excessive pixel counts.
MAX_IMAGE_SIZE = int(os.getenv("MAX_IMAGE_SIZE", 10 * 1024 * 1024)) # Default 10MB
MAX_BODY_SIZE = int(os.getenv("MAX_BODY_SIZE", 15 * 1024 * 1024))   # Default 15MB
MAX_PIXELS = int(os.getenv("MAX_PIXELS", 100_000_000))            # Default 100MP

def _prepare_rgb_pil_image(img: Image.Image) -> Image.Image:
    """Eagerly decompress PIL image pixels and normalize to RGB outside the OCR semaphore."""
    img.load()
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


async def _get_image_and_options_from_request(
    request: Request,
    file: Optional[UploadFile],
) -> Tuple[Image.Image, str, Dict[str, Optional[bool]]]:
    """
    HTTP リクエストから PIL Image、ファイル名、および任意の OCR オプションを抽出する。
    JSON ボディ経由の場合は character_inclusion / rich_markdown / table_structure も取得する。
    """
    import src.api.main as main_mod

    max_img_size = getattr(main_mod, "MAX_IMAGE_SIZE", MAX_IMAGE_SIZE)
    max_body_size = getattr(main_mod, "MAX_BODY_SIZE", MAX_BODY_SIZE)
    max_pixels = getattr(main_mod, "MAX_PIXELS", MAX_PIXELS)

    img = None
    filename = "image.jpg"
    options: Dict[str, Optional[bool]] = {
        "character_inclusion": None,
        "rich_markdown": None,
        "table_structure": None,
    }
    try:
        if file:
            # Handle multipart/form-data
            try:
                contents = await file.read(max_img_size + 1)
            except ClientDisconnect:
                logger.warning("Client disconnected during file upload")
                raise HTTPException(status_code=499, detail="Client closed connection")
            if len(contents) > max_img_size:
                raise HTTPException(status_code=413, detail="File too large")
            img = await asyncio.to_thread(Image.open, io.BytesIO(contents))
            filename = file.filename or "uploaded_image.jpg"
        else:
            # Handle JSON body (Base64)
            cl = request.headers.get("Content-Length")
            if cl and int(cl) > max_body_size:
                raise HTTPException(status_code=413, detail="Request body too large")

            chunks = []
            total_size = 0
            try:
                async for chunk in request.stream():
                    total_size += len(chunk)
                    if total_size > max_body_size:
                        raise HTTPException(status_code=413, detail="Request body too large")
                    chunks.append(chunk)
            except ClientDisconnect:
                logger.warning("Client disconnected during body streaming")
                raise HTTPException(status_code=499, detail="Client closed connection")

            if not chunks:
                raise HTTPException(status_code=400, detail="Empty request body")

            body_bytes = b"".join(chunks)
            body = json.loads(body_bytes)
            ocr_req = OCRRequest(**body)
            options = {
                "character_inclusion": ocr_req.character_inclusion,
                "rich_markdown": ocr_req.rich_markdown,
                "table_structure": ocr_req.table_structure,
            }
            # Remove data URI prefix if present
            header, encoded = ocr_req.image.split(",", 1) if "," in ocr_req.image else (None, ocr_req.image)
            contents = await asyncio.to_thread(base64.b64decode, encoded)
            img = await asyncio.to_thread(Image.open, io.BytesIO(contents))
            filename = "base64_image.jpg"
    except HTTPException:
        raise
    except (binascii.Error, PIL.UnidentifiedImageError, ValueError, pydantic.ValidationError) as e:
        # Catch image decoding errors and return 400 Bad Request
        logger.warning(f"Invalid image request: {str(e)}")
        raise HTTPException(status_code=400, detail="Invalid request: Invalid image data or format")
    except Exception as e:
        # Check if it's already an HTTPException (raised from file size/body size checks)
        if isinstance(e, HTTPException):
            raise e
        logger.exception("Unexpected error while parsing image from request")
        raise HTTPException(status_code=500, detail="An internal error occurred while processing the request")

    if img is None:
        raise HTTPException(status_code=400, detail="No image provided")

    # Final dimension check BEFORE decompressing pixel data (Decompression Bomb protection)
    if img.width * img.height > max_pixels:
        raise HTTPException(status_code=400, detail="Image dimensions too large")

    try:
        img = await asyncio.to_thread(_prepare_rgb_pil_image, img)
    except (OSError, PIL.UnidentifiedImageError, ValueError) as e:
        logger.warning(f"Failed to decode image pixels: {str(e)}")
        raise HTTPException(status_code=400, detail="Invalid request: Invalid image data or format")

    return img, filename, options


async def _get_image_from_request(request: Request, file: Optional[UploadFile]):
    """
    既存呼び出し元との後方互換性を維持するためのラッパー関数。
    """
    img, filename, _ = await _get_image_and_options_from_request(request, file)
    return img, filename
