import os
import threading
from grm_rubric.registry import HANDLER_REGISTRY


@HANDLER_REGISTRY.register("grm_handler")
class GrmHandler:

    def __init__(self, args, pipeline2output_maps):
        
        self.handlers2func = {
            "grm": self.grm_handler
        }
        self.handlers2file = {}

        self.output_dir = args.inference.output_dir
        self.pipeline2output_maps = pipeline2output_maps
        self._init_file()
        self.lock = threading.Lock()
        
        
    def _init_file(self):
        
        os.makedirs(self.output_dir, exist_ok=True)
        for k, v in self.pipeline2output_maps.items():
            assert k in self.handlers2func.keys()
            self.handlers2file[k] = os.path.join(self.output_dir, v)
        print(f"[GrmHandler]: {self.handlers2file}")
    
    def get_output_file(self, pipeline):
        return self.handlers2file[pipeline]

    def run(self, pipeline, results, **args):
        
        assert pipeline in self.handlers2func.keys()
        output_file = self.handlers2file[pipeline]
        
        # print(f"==> save file {output_file}")
        self.handlers2func[pipeline](output_file, results, **args)

    def grm_handler(self, output_file, batch_dataset, **args):
        
        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    try:
                        fw.write(data.dumps_grm() + "\n")
                    except Exception as e:
                        print(f"[Error] pairwise_judge_handler ->{e}")