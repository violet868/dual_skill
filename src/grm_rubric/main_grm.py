import hydra
from omegaconf import DictConfig, OmegaConf
from types import SimpleNamespace

from grm_rubric.registry import PIPELINE_REGISTRY

import grm_rubric.pipeline
import grm_rubric.dataloader
import grm_rubric.handler
import grm_rubric.metrics
import grm_rubric.agent_loop
import grm_rubric.interaction

def _params(cfg):
    return SimpleNamespace(**OmegaConf.to_container(cfg, resolve=True))

@hydra.main(config_path="config",config_name="grm", version_base=None)
def main(cfg: DictConfig):

    print(f"{cfg.inference.pipeline} pipeline running parameter: {cfg}")

    pipeline = PIPELINE_REGISTRY.build(cfg.inference.pipeline, args=cfg)
    
    pipeline.run_pipe()
    
if __name__ == '__main__':
    main()
