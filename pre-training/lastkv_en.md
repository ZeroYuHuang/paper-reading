# Last Layer Key-Value Cache is All You Need

2026-12-26 · Reading in progress · #Pretraining #Transformer #KVCache #Recurrence

Zefan Cai et al., COLM 2026 Efficient Reasoning Workshop, Spotlight. Figure and table numbers refer to the 25-page [OpenReview PDF](https://openreview.net/pdf?id=7EzHdJarRE). See also the [project page](https://zefancai.com/LastKV.github.io/) and [code](https://github.com/Zefan-Cai/LastKV).

## 1. Follow the orange arrow in Figure 1

**Can the first layer of a new passage use what a deep layer has already worked out about an earlier passage?**

Consider “Lin handed Zhou a key. Zhou put it in the drawer.” Suppose a deep representation of “it” already identifies the key. When the next passage asks where the key is, can its first layer retrieve that representation directly?

In a 12-layer Transformer, layer 1 reads historical layer-1 KV. Later layers can use contextual information, but the past layer-12 KV has no direct path into the new layer 1. LastKV adds that path. This example illustrates access to information. The paper does not test whether a particular head resolves the pronoun.

Two questions follow.

- **Storage.** Can every layer read a single copy of distant history?
- **Computation.** If a new chunk reads deep history early and then writes its own deep states, does this repeated processing improve performance?

## 2. Trace a query through three chunks

Start with `reusekv`. Split the input into A, B and C, each four tokens long. Consider layer 1 at C’s second token. Write `KV(X, l)` for the keys and values of chunk X at layer l.

| Positions | Transformer | LastKV, Eq. (5) | With blending, Eq. (8) |
| --- | --- | --- | --- |
| Four in A | KV(A, 1) | KV(A, 12) | KV(A, 12) |
| Four in B | KV(B, 1) | KV(B, 12) | Head-wise mix of KV(B, 1) and KV(B, 12) |
| First two in C | First two entries of KV(C, 1) | Same | Same |

In all three cases the query comes from layer 1 of C and sees **ten positions**. Concatenate the three key segments along the sequence dimension, do the same for values, and apply causal attention once. Different layers can retrieve different information from shared KV because each computes its own queries.

### Why chunks?

In Eq. (3), token 2 needs token 1’s last-layer KV before its own first attention layer can finish. Even with all inputs known during training, a causal mask cannot remove this dependency.

Eq. (5) moves the dependency to chunk boundaries. Once A finishes, every layer of B can read A’s deep KV. The history B writes is then available to C. **A’s cached entries stay fixed. New entries in B can carry the results of further computation on A.** A 32K sequence with 4K chunks requires eight sequential chunks with parallel training inside each. A single chunk spanning the sequence removes cross-chunk feedback.

### Why keep the previous chunk?

The last query in B reads B through its own layer’s KV. One query later, all those same tokens would switch to last-layer KV. Eqs. (6)–(8) retain layer-local information for one more chunk. Each KV head in layer l learns a sigmoid gate initialized at 0.5. Keys and values share the gate.

```text
K_mix(B, l) = (1 − α) K(B, l) + α K(B, L)
V_mix(B, l) = (1 − α) V(B, l) + α V(B, L)
```

Mixing happens before attention. Each position still contributes one key and one value. The gate has no explicit dependence on the query’s distance from the boundary.

Appendix B, Table 6 measures the first query’s NLL relative to the preceding 32 queries at each boundary. At 124M the excess is **+1.2024 nats** without blending and **+0.0463** with blending. The first query in a new chunk predicts its second token. The comparison uses separately trained checkpoints.

## 3. Which tensor does “last layer” refer to?

By Eq. (1), the last attention layer projects keys and values from its input. Appendix J.1 and Figure 9 distinguish three ways to construct history.

| Variant | Source of distant history | Do receiving layers share projected KV? |
| --- | --- | --- |
| `reusekv` | The actual last attention layer’s K and V, projected from normalized H^(L−1) | Yes |
| `sharekv` | Final output H^L and an extra shared pair of projections | Yes |
| `perlayerkv` | Final output H^L and each receiving layer’s own projections | Only the source representation is shared. The resulting KV can differ. |

For `perlayerkv`, storing only H^L requires projection on read. Caching all the projected results would change the physical storage cost. An implementation comparison should specify the tensors held in memory, the bandwidth used to read them and any recomputation.

## 4. How much memory does this save?

Let L denote depth, T the number of processed tokens and C the chunk size. Eqs. (9)–(10) count persistent KV at a completed chunk boundary in units of one position at one layer, assuming equal widths and deduplicated storage.

```text
Transformer    L × T
LastKV         (T − C) + L × C = T + (L − 1) × C
Ratio          1/L + (1 − 1/L) × C/T
```

For 12 layers, a 32K context and 4K chunks, the first seven chunks retain one layer each and the most recent chunk retains all 12. That gives 19 chunk-layer entries versus 8 × 12 = 96. The ratio is **19/96 ≈ 19.8%**, a 5.05-fold reduction. It approaches 1/12 as the number of chunks grows.

The inference implementation in Appendix I allocates two local banks for the previous and current chunks, giving `T + 2LC` physical positions. In Table 10, the 760M configuration uses 1.875 GiB of KV after a 128K prefill versus 18.000 GiB for the Transformer. Weights, workspaces and training activations are separate. Dense attention remains quadratic because queries can still read all visible positions.

Training takes longer. In Table 11, at 760M, 32K context and batch size one, 4K chunks increase step time from 2.911 to 3.283 seconds, about 13%. With 1K chunks, feedback is more frequent and each step takes 2.11 times as long as its matched baseline.

## 5. What is the evidence for recurrence?

### Read Tables 1 and 7 together

Appendix C reports 10B and 40B training tokens from scratch at 124M and 760M respectively, with a 32K context and matched data and token budgets within each scale. Mean RULER weights 4K, 8K, 16K and 32K equally. Tail loss covers positions from 30,000 onwards.

| Scale | Transformer mean RULER | LastKV in Table 1 | Direct reuse RULER | Tail loss, baseline → Table 1 |
| --- | ---: | ---: | ---: | ---: |
| 124M | 16.52 | 20.05 (perlayerkv) | 17.5 | 3.0869 → 3.1067 |
| 760M | 34.2 | 34.3 (sharekv) | 30.7 | 2.598 → 2.556 |

At 124M retrieval improves while tail loss worsens slightly. At 760M the headline mean is essentially tied. The 32K score rises from 23.6 to 27.0 while the 4K score falls from 41.7 to 39.2. **Direct reuse scores only 30.7 at 760M.** These results support the usefulness of a common deep history while leaving open when the last attention layer’s unmodified KV will suffice.

### Interpret Figure 8 with the right control

Take A and B as context and C as the final target. Both models expose deep history to C. The key difference is whether B’s shallow layers already read A’s deep KV while building B. The control uses layer-local attention to encode the context and switches to shared deep KV only at C. The target sees the same form of history in both cases, though its numerical contents can differ.

In the 124M long-context comparison, adding recurrence raises mean RULER from **9.43 to 17.52** with both tail losses rounding to 3.10. This suggests that how the model builds history matters for retrieval. Against Table 1’s standard Transformer at 16.52, the gain for this variant is 1.00 point. The 8.09-point gap is relative to the nonrecurrent control.

Figure 2 and Appendix A ask a different question. Detaching feedback leaves the forward computation unchanged and cuts a backward path from later shallow to earlier deep layers. These probes use a randomly initialized six-layer model. They establish gradient connectivity. Measuring its contribution to quality would require matched training runs with and without that gradient path.

## 6. Questions for the next pass

1. Trace A → B → C in Figure 1. If A’s stored KV never changes, how can C still benefit from another round of computation on A?
2. The 760M comparison of `sharekv` and `reusekv` changes both the source activation and the projection weights. Which experiment could vary just one factor?
3. In Figure 8 the control switches how it reads history only at the target. How much does that transition cost? Hold target access and boundary blending fixed, then vary context construction and gradient detachment separately.
