"""Evaluation building blocks used by ``rag/evaluation.py`` (which keeps execution, recording, replay and parity):

* ``dataset``: the question set and its reference fields (references are read only after generation);
* ``usage``: usage and cost accounting from the recorded model exchanges;
* ``metrics``: deterministic metrics with explicit denominators;
* ``annotations``: structured answer-quality annotations (human or otherwise labelled) and agreement statistics;
* ``judge``: one optional, structured LLM-as-a-judge (tested offline; never ground truth);
* ``analysis``: offline re-analysis of saved reports (historical comparison, regression fixtures).
"""
