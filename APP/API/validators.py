from fastapi import UploadFile , File , HTTPException,status

ALLOWED_CONTENT_TYPES={
    "image/png",
    "image/jpeg",
    "image/jpg"
}

MAX_FILE_SIZE=5*1024*1024

async def validate_upload_file(file: UploadFile):

    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PNG and JPEG  and JPG images are supported."
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty."
        )


    if len(contents)>MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File size exceeds 5MB."
        )

    await file.seek(0) # come to the head of the file

    return contents




