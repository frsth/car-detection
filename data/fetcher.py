import requests
import cv2
import numpy as np

class ImageFetcher:

    def __init__(self, timeout = 10):
        self.timeout = timeout

    def from_url(self, url: str) -> np.ndarray:
        try:
            resp = requests.get(url, timeout=self.timeout)
            img_array = np.frombuffer(resp.content, np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        except:
            print('error fetching image')
            return None
        return img
