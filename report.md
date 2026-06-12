# One-Page Report: FashionMNIST Active Learning

## Motivation

We compared label-selection strategies when only part of the training set can be labeled.

## Dataset and Method

The experiment used real FashionMNIST. We compared random sampling, least-confidence sampling, and margin uncertainty sampling across label budgets from 200 to 4,000.

## Results

At 4,000 labels, least-confidence achieved 0.8304 accuracy, margin achieved 0.8284, and random sampling achieved 0.8180.

## Interpretation

Uncertainty sampling becomes useful after the model has enough labels to estimate uncertainty. With only 200 labels, random sampling is still competitive.

## Conclusion

Active learning can reduce labeling needs, but the acquisition strategy must be evaluated across budgets, not at one point only.
