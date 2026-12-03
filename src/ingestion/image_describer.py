"""
Image Description Module
========================

This module handles image description using Groq's Vision LLM (Llama 3.2 Vision).
It takes base64-encoded images from PDF extraction and generates textual
descriptions suitable for embedding and retrieval.

Key Features:
- Base64 image input (from PDF extraction) or file path
- PIL Image object support
- Configurable prompts for different description styles
- Error handling with graceful fallback
- Batch processing support (sequential)
- Data URL prefix handling

Dependencies:
- Groq Python SDK: Vision LLM API
- Pillow (PIL): Image processing
- base64: Image encoding/decoding

Usage:
    from ingestion import ImageDescriber, create_image_describer

    # Create describer (uses config for API key and model)
    describer = create_image_describer()

    # Describe base64 image from PDF extraction
    description = describer.describe_image(base64_string)

    # Or from file path
    description = describer.describe_image_from_path("image.jpg")

    # Or from PIL Image
    description = describer.describe_image_from_pil(pil_image)
"""

import os
import base64
import json
from typing import Optional, Dict, Any
from dataclasses import dataclass
from PIL import Image
import io
from groq import Groq

from config import config


@dataclass
class ImageDescription:
    """
    Result of image description generation.

    Attributes:
        description: Textual description of the image content
        confidence: Confidence score (1.0 = success, 0.0 = error)
        metadata: Additional info (model used, prompt length, errors)
    """
    description: str
    confidence: float = 1.0
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class ImageDescriber:
    """
    Describes images using Groq's Vision LLM (Llama 3.2 Vision).

    This class wraps the Groq Vision API to generate textual descriptions
    of images extracted from PDFs. It handles base64 encoding, data URLs,
    and various input formats (base64 string, file path, PIL Image).

    The default prompt asks the LLM to describe:
    1. Type of visual (chart, diagram, photo, table, etc.)
    2. Key data, labels, or text visible
    3. Apparent purpose or meaning

    Configuration:
    - Model: llama-3.2-90b-vision-preview (from config)
    - Temperature: 0.1 (focused, deterministic)
    - Max tokens: 1024 (detailed descriptions)

    Example:
        describer = ImageDescriber()
        result = describer.describe_image(base64_string)
        print(result.description)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        prompt: Optional[str] = None,
    ):
        """
        Initialize the image describer.

        Args:
            api_key: Groq API key (defaults to config.groq_api_key from env)
            model: Vision model name (defaults to config.vision_llm_model)
            temperature: Sampling temperature (0.0-1.0, lower = more deterministic)
            max_tokens: Maximum tokens in response
            prompt: Custom prompt for image description (defaults to config)
        """
        # Use config defaults if not provided
        self.api_key = api_key or config.groq_api_key
        self.model = model or config.vision_llm_model
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Load prompt from config or use default
        self.prompt = prompt or config.get("ingestion", "image_description_prompt",
            "Describe this image in detail. Focus on: "
            "1. What type of visual it is (chart, diagram, photo, table, etc.) "
            "2. Key data, labels, or text visible "
            "3. The apparent purpose or meaning. "
            "Be concise but comprehensive.")

        # Validate API key
        if not self.api_key:
            raise ValueError("Groq API key required. Set GROQ_API_KEY environment variable.")

        # Initialize Groq client
        self.client = Groq(api_key=self.api_key)

    def describe_image(self, image_data: str, is_base64: bool = True) -> ImageDescription:
        """
        Describe an image using Groq Vision LLM.

        This is the main method. It takes a base64-encoded image (as extracted
        from PDF by Unstructured.io) or a file path, sends it to Groq's
        Vision LLM, and returns a structured description.

        Args:
            image_data: Base64 encoded image string OR file path
            is_base64: Whether image_data is base64 encoded (True) or file path (False)

        Returns:
            ImageDescription with description text, confidence, and metadata
        """
        try:
            if is_base64:
                # Clean and validate base64 string
                image_base64 = self._ensure_base64(image_data)
                # Create data URL for Groq API
                image_url = f"data:image/jpeg;base64,{image_base64}"
            else:
                # Load image from file path and encode
                with open(image_data, "rb") as f:
                    image_base64 = base64.b64encode(f.read()).decode()
                image_url = f"data:image/jpeg;base64,{image_base64}"

            # Call Groq Vision API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self.prompt},
                            {"type": "image_url", "image_url": {"url": image_url}}
                        ]
                    }
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            # Extract description from response
            description = response.choices[0].message.content.strip()

            return ImageDescription(
                description=description,
                confidence=1.0,
                metadata={"model": self.model, "prompt_length": len(self.prompt)}
            )

        except Exception as e:
            # Graceful error handling - return error description
            return ImageDescription(
                description=f"[Error describing image: {str(e)}]",
                confidence=0.0,
                metadata={"error": str(e)}
            )

    def describe_image_from_path(self, image_path: str) -> ImageDescription:
        """
        Describe an image from a file path.

        Convenience method that loads the image from disk and encodes it.

        Args:
            image_path: Path to image file

        Returns:
            ImageDescription
        """
        return self.describe_image(image_data=image_path, is_base64=False)

    def describe_image_from_pil(self, pil_image: Image.Image) -> ImageDescription:
        """
        Describe a PIL Image object directly.

        Converts PIL Image to JPEG base64 in memory, avoiding disk I/O.

        Args:
            pil_image: PIL Image object

        Returns:
            ImageDescription
        """
        buffered = io.BytesIO()
        pil_image.save(buffered, format="JPEG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()
        return self.describe_image(img_base64, is_base64=True)

    def _ensure_base64(self, data: str) -> str:
        """
        Ensure data is valid base64 by stripping data URL prefix if present.

        Handles data URLs like: "data:image/jpeg;base64,/9j/4AAQ..."

        Args:
            data: Base64 string, possibly with data URL prefix

        Returns:
            Clean base64 string without prefix
        """
        # Remove data URL prefix if present
        if data.startswith("data:image"):
            data = data.split(",")[1]
        return data

    def batch_describe(self, images: list, max_concurrent: int = 3) -> list:
        """
        Describe multiple images sequentially.

        Note: Currently sequential. The max_concurrent parameter is reserved
        for future async/parallel implementation.

        Args:
            images: List of base64 strings or file paths
            max_concurrent: Reserved for future async support

        Returns:
            List of ImageDescription objects
        """
        results = []
        for img in images:
            results.append(self.describe_image(img))
        return results


def create_image_describer(**kwargs) -> ImageDescriber:
    """
    Factory function to create ImageDescriber instance.

    Allows dependency injection and easier testing.

    Args:
        **kwargs: Arguments passed to ImageDescriber constructor

    Returns:
        ImageDescriber instance
    """
    return ImageDescriber(**kwargs)