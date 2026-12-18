
import secrets

from fastapi import Header, HTTPException, status

from src.api.config import get_settings


def verify_api_key(
    api_key: str | None = Header(
        default=None,
        alias="X-API-Key"
    )
):
    """
    Verify the API key supplied in the request header.
    """

    settings = get_settings()

    # Reject requests without an API key
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "success": False,
                "error": {
                    "code": "MISSING_API_KEY",
                    "message": "API key is required."
                }
            },
            headers={"WWW-Authenticate": "ApiKey"},
        )

    # Compare the supplied key with the configured key
    if not secrets.compare_digest(
        api_key,
        settings.api_key
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "success": False,
                "error": {
                    "code": "INVALID_API_KEY",
                    "message": "Invalid API key."
                }
            },
            headers={"WWW-Authenticate": "ApiKey"},
        )

    return True
