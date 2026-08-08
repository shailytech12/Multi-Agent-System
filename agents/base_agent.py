from abc import ABC, abstractmethod

class BaseAgent(ABC):
    @abstractmethod
    def generate(self, prompt:str, feedback:str="", iteration:int=0)->str:
        pass