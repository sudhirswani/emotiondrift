import re
import emoji
import contractions

from src.utils import Logger

logger = Logger.get_logger(__name__)


class TextCleaner:
    """
    Cleans raw social media text before emotion extraction.
    """

    @staticmethod
    def clean(text: str) -> str:
        """
        Clean a single text.

        Parameters
        ----------
        text : str

        Returns
        -------
        str
        """

        if text is None:
            return ""

        if not isinstance(text, str):
            text = str(text)

        text = text.strip()

        if len(text) == 0:
            return ""
        
        if text == '[removed]':
            return ""

        # Expand contractions
        text = contractions.fix(text)

        # Convert emojis to words
        text = emoji.demojize(
            text,
            delimiters=(" ", " ")
        )

        # Lowercase
        text = text.lower()

        # Remove URLs
        text = re.sub(
            r"http\S+|www\S+|https\S+",
            "",
            text
        )

        # Reduce repeated letters only (e.g., "sooooo" -> "soo")
        text = re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", text)

        # Then normalize repeated punctuation (e.g., "!!!!!" -> "!")
        text = re.sub(r"([!?.,])\1{1,}", r"\1", text)

        # Remove extra spaces
        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()