import uuid
from typing import Optional, Union, List, Dict, Any


class Data:

    def __init__(self, json_item):
        
        assert isinstance(json_item, dict) and 'id' in json_item and 'suffix' in json_item
        
        self._id = json_item['id']
        self.suffix = json_item['suffix']

        self.query: Dict[str, Optional[Any]] = {
            "text_content": None,
            "image_content": None,
            "video_content": None,
            "audio_content": None,
        }

        self.response: Dict[str, Optional[Any]] = {
            "text_content": None,
            "image_content": None,
            "video_content": None,
            "audio_content": None,
        }

        if json_item:
            if 'suffix' in json_item:
                self.suffix = json_item['suffix']
                self._id = json_item['id']
            
            for k, v in json_item.items():
                if k == "suffix" or k == "id":
                    continue
                if hasattr(self, k):
                    setattr(self, k, v)

    @property
    def id(self):
        return self._id

    def dumps(self):

        return {
            "id": self._id,
            "suffix": self.suffix,
            "query": self.query,
            "response": self.response,
        }


class PairedData(Data):

    def __init__(self, json_item):
        super().__init__(json_item)

        self.chosen: Dict[str, Optional[Any]] = {
            "text_content": None,
            "image_content": None,
            "video_content": None,
            "audio_content": None,
        }

        self.rejected: Dict[str, Optional[Any]] = {
            "text_content": None,
            "image_content": None,
            "video_content": None,
            "audio_content": None,
        }

        if json_item:
            if 'suffix' in json_item:
                self.suffix = json_item['suffix']
                self._id = json_item['id']
            
            for k, v in json_item.items():
                if k == "suffix" or k == "id":
                    continue
                if hasattr(self, k):
                    setattr(self, k, v)

    def dumps(self):

        return {
            "id": self._id,
            "suffix": self.suffix,
            "query": self.query,
            "chosen": self.chosen,
            "rejected": self.rejected
        }
