from itertools import chain
import random
import uuid
import json


from .data import PairedData
from grm_rubric.utils import *

class Traj:

    def __init__(self):
    
        self.paired_data = None

        self.conversations = []
        self.llm_response = []
        self._answer = None

    @property
    def id(self):
        return self.paired_data.id

    @property
    def answer(self):
        return self._answer
    
    @property
    def query(self):
        return self.paired_data.query

    @property
    def response_1(self):

        if self.answer == 0:
            return self.paired_data.chosen
        elif self.answer == 1:
            return self.paired_data.rejected
        else:
            raise ValueError(f"Unexpected answer value: {self.answer}")


    @property
    def response_2(self):
        
        if self.answer == 1:
            return self.paired_data.chosen
        elif self.answer == 0:
            return self.paired_data.rejected
        else:
            raise ValueError(f"Unexpected answer value: {self.answer}")

    def loads(self, data: dict, shuffle: bool=False):
        
        if self._answer is not None:
            raise ValueError(f"When answer was set, you cannot load data again ! check your code !")
        
        if shuffle:
            if "answer" in data:
                raise ValueError(f"You want to ramdom select who is the Response A or B, but you provide answer in `data`! It's conflict, maybe there is a bug! Check your code !")
            if random.random() > 0.5:
                self._answer = 0
            else:
                self._answer = 1
        else:
            self._answer = data["answer"]
            assert self._answer in [0, 1]
        
        FORBIDDEN_LOADS_ITEM = ["answer", "llm_response"]
        for key, value in data.items():
            
            if key == "paired_data":
                assert isinstance(value, PairedData)
            if key in FORBIDDEN_LOADS_ITEM:
                continue
            setattr(self, key, value)


    
    def dumps(self):
        
        results = {}
        for attr_name, attr_value in self.__dict__.items():
            
            if attr_name == "paired_data":
                results[attr_name] = attr_value.dumps()
                continue
            
            if attr_value is not None:
                if attr_name == "_answer":
                    results["answer"] = attr_value
                else:
                    results[attr_name] = attr_value
        
        return results