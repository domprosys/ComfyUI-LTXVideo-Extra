from .nodes import LTXVImgToVideoInplaceAtIndex

NODE_CLASS_MAPPINGS = {
    "LTXVImgToVideoInplaceAtIndex": LTXVImgToVideoInplaceAtIndex,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LTXVImgToVideoInplaceAtIndex": "LTXV Img To Video Inplace At Index",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
