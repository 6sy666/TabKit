## Third-party attribution — H2OFM

The following parts of this package are adapted from
[amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) **v2.3.1** (`chronos-forecasting==2.3.1`),
licensed under **Apache-2.0**:

- `src/h2ofm/timeh2o/_pipeline/df_utils.py`: dataframe validation,
  normalization, frequency inference and future-frame construction, adapted
  from `chronos/df_utils.py`.
- `src/h2ofm/timeh2o/_pipeline/utils.py`: quantile interpolation and weighted
  quantiles, adapted from `chronos/utils.py`.
- `src/h2ofm/timeh2o/_pipeline/decoding.py`: autoregressive unrolling for
  long horizons (one path per quantile, context sliding, per-step prediction)
  and the probability mass per quantile level, adapted from
  `chronos/chronos2/pipeline.py`.
- `src/h2ofm/timeh2o/_pipeline/pipeline.py`: the context-length handling of
  `predict`, adapted from `chronos/chronos2/pipeline.py`.
- `src/h2ofm/timeh2o/_data/dataset.py`: batch construction (context slicing
  and left padding), adapted from `chronos/chronos2/dataset.py`.
- `TimeH2O.forecast_df`: the dataframe interface, modeled on the Chronos-2
  pipeline's `predict_df`.

These files are modified by H2O.ai and say so in their headers. The TimeH2O
model itself is an independent implementation; methods it builds on are
credited below. The license is in `LICENSE`. Upstream notice, reproduced as
required by section 4(d) of the license:

    Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

The following parts are adapted from
[soda-inria/tabicl](https://github.com/soda-inria/tabicl) **v2.1.1**
(`tabicl==2.1.1`), licensed under the **BSD 3-Clause License**:

- `src/h2ofm/tabh2o/_model/layers.py`: the attention blocks, induced set
  attention, query-aware scalable softmax and rotary position embeddings,
  adapted from `tabicl/_model/layers.py`, `attention.py`, `encoders.py`,
  `ssmax.py` and `rope.py`.
- `src/h2ofm/tabh2o/_model/model.py`: column embedding, row interaction and
  in-context learning, with mixed-radix label embedding and hierarchical
  classification for many classes, adapted from `tabicl/_model/embedding.py`,
  `interaction.py`, `learning.py` and `tabicl.py`.
- `src/h2ofm/tabh2o/_preprocess.py`: feature encoding, normalization, outlier
  clipping and the Latin-square feature orders of the ensemble, adapted from
  `tabicl/_sklearn/preprocessing.py`.
- `src/h2ofm/tabh2o/_api.py`: the ensemble and its aggregation, adapted from
  `tabicl/_sklearn/classifier.py` and `regressor.py`.

These files are modified by H2O.ai and say so in their headers. Upstream
notice and license, reproduced as required by its conditions:

    Copyright (c) 2025, Soda team @ Inria

    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions are met:

    1. Redistributions of source code must retain the above copyright notice, this
       list of conditions and the following disclaimer.

    2. Redistributions in binary form must reproduce the above copyright notice,
       this list of conditions and the following disclaimer in the documentation
       and/or other materials provided with the distribution.

    3. Neither the name of the copyright holder nor the names of its
       contributors may be used to endorse or promote products derived from
       this software without specific prior written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
    AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
    IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
    DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
    FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
    DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
    SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
    CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
    OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
    OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

**Method references:**

| Method                                                | Reference                                                                                                                                                              |
| ----------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Causal arcsinh scaling and residual patch projections | [Toto 2.0](https://arxiv.org/abs/2605.20119)                                                                                                                            |
| CPM and parallel forecasting                          | [TiRex](https://arxiv.org/abs/2505.23719), [Toto 2.0](https://arxiv.org/abs/2605.20119)                                                                                  |
| CPM iterative RevIN                                   | Google Research's TimesFM 3.0 team, [iterative refinement](https://github.com/google-research/timesfm/blob/master/src/timesfm3/torch/cpm_revin_refine.py) (2026)         |
| Cross-variate attention                               | [Chronos-2](https://arxiv.org/abs/2510.15821)                                                                                                                           |
| Column, row and in-context stages (TabH2O)            | [TabICL](https://arxiv.org/abs/2502.05564), [TabICLv2](https://arxiv.org/abs/2602.11139)                                                                                 |
| Induced set attention (TabH2O)                        | [Set Transformer](https://arxiv.org/abs/1810.00825)                                                                                                                     |
| Scalable softmax (TabH2O)                             | [Scalable-Softmax](https://arxiv.org/abs/2501.19399)                                                                                                                    |
| Future-covariate lookahead                            | [TimesFM 3.0](https://github.com/google-research/timesfm)                                                                                                               |
| Layers and scaling                                    | [RoPE](https://arxiv.org/abs/2104.09864), [RMSNorm](https://arxiv.org/abs/1910.07467), [SwiGLU](https://arxiv.org/abs/2002.05202), [µP](https://arxiv.org/abs/2203.03466) |
| Patch-size resizing of stem and head (PI-resize)      | [FlexiViT](https://arxiv.org/abs/2212.08013)                                                                                                                            |
| RevIN                                                 | Taesung Kim et al., [RevIN](https://openreview.net/forum?id=cGDAkQo1C0p) (ICLR 2022)                                                                                     |
| Test-time quantile averaging                          | [Vincentization](https://doi.org/10.1287/mnsc.1120.1667)                                                                                                                |
