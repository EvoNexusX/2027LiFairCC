# FairCC

The code is organized into three folders, one for each experiment in the paper. The `masked_onemax` folder contains the constructed pseudo-Boolean experiments; run the `run_*.py` files in it, starting with `run_formal.py`. The `mwis` folder contains the MWIS experiments; run `run_instances.py` first to build the 186 public instances, then the other `run_*.py` files. The `llm_mas` folder contains the LLM multi-agent experiment; run `run_qualification.py` first, then `run_experiment.py` once per seed. Install the dependencies with `pip install -r requirements.txt` (Python 3.12).

## Citation

Fairness in Cooperative Coevolution: Ownership, Order, and Share, *Proceedings of the AAAI Conference on Artificial Intelligence*, 2027.

```bibtex
@inproceedings{li2027faircc,
  title     = {Fairness in Cooperative Coevolution: Ownership, Order, and Share},
  author    = {Li, Shengchang and Dai, Hao and Xu, Peilan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
