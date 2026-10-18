# Tutorials

```{toctree}
:maxdepth: 1
:hidden:

Protein Sequence Optimization <protein_optimization>
DNA Sequence Optimization <dna_optimization>
RNA Sequence Optimization <rna_optimization>
```



This section provides comprehensive, hands-on tutorials showcasing how to use **BioGA-X** for real-world biological sequence design and in silico directed evolution across biological domains.

---

## Featured Tutorials

<div class="tutorials-container">

<div class="tutorial-card featured">
<div class="tutorial-card-header">
<h3 class="tutorial-card-title">Protein Sequence Optimization: In Silico Evolution of Plastid Transit Peptides (pTP)</h3>
</div>
<div class="tutorial-badges">
<span class="tutorial-badge blue">Interactive Notebook</span>
<span class="tutorial-badge green">Protein / Peptide</span>
<span class="tutorial-badge purple">Plastid Transit Peptide (pTP)</span>
<span class="tutorial-badge blue">1D CNN Predictor</span>
<span class="tutorial-badge green">Pareto Multi-Objective</span>
</div>
<div class="tutorial-card-desc">
A complete, step-by-step guided notebook on engineering polypeptide sequences for organelle targeting. Grounded in the <a href="https://github.com/brent88310070/PlastidTP" target="_blank">PlastidTP</a> framework, learn how to steer directed in silico evolution to maximize predicted chloroplast-targeting probability while protecting the translation initiation Methionine (<code>M</code>) and maintaining global sequence viability via NSGA-II. Features custom TorchScript model integration, 20-amino-acid one-hot tensor formatting, Sequence Logo with reference alignment, dual-axis convergence monitoring, and Pareto trade-off scatter visualization.
</div>
<div class="tutorial-card-footer">
<span style="font-size: 0.85em; color: #64748b;">Includes full executable code cells, runtime logs, and high-resolution output figures.</span>
<a href="protein_optimization.html" target="_blank" class="tutorial-action-btn" style="color: #ffffff !important; text-decoration: none !important;">Launch Tutorial in New Tab ↗</a>
</div>
</div>

<div class="tutorial-card featured">
<div class="tutorial-card-header">
<h3 class="tutorial-card-title">DNA Sequence Optimization: Promoter Engineering & Motif Protection</h3>
</div>
<div class="tutorial-badges">
<span class="tutorial-badge blue">Interactive Notebook</span>
<span class="tutorial-badge green">DNA / Promoter</span>
<span class="tutorial-badge purple">Motif Formation & Protection</span>
<span class="tutorial-badge blue">1D CNN Predictor</span>
<span class="tutorial-badge green">Pareto Multi-Objective</span>
</div>
<div class="tutorial-card-desc">
A complete, step-by-step guided notebook on engineering regulatory DNA elements (1500 nt promoters). Learn how to steer in silico directed evolution to maximize transcriptional activity predicted by a 1D Convolutional Neural Network while dynamically discovering, forming, and protecting critical transcription factor binding motifs (<code>GAATATTC</code>). Features custom TorchScript model integration, dual-axis convergence monitoring, Pareto frontier trade-off analysis, motif accumulation trajectories, and spatial distribution mapping.
</div>
<div class="tutorial-card-footer">
<span style="font-size: 0.85em; color: #64748b;">Includes full executable code cells, runtime logs, and high-resolution output figures.</span>
<a href="dna_optimization.html" target="_blank" class="tutorial-action-btn" style="color: #ffffff !important; text-decoration: none !important;">Launch Tutorial in New Tab ↗</a>
</div>
</div>

<div class="tutorial-card featured">
<div class="tutorial-card-header">
<h3 class="tutorial-card-title">RNA Sequence Optimization: mRNA CDS & 5' UTR Engineering</h3>
</div>
<div class="tutorial-badges">
<span class="tutorial-badge blue">Interactive Notebook</span>
<span class="tutorial-badge green">RNA / mRNA</span>
<span class="tutorial-badge purple">5' UTR & CDS</span>
<span class="tutorial-badge blue">Synonymous Codons</span>
<span class="tutorial-badge green">Pareto Multi-Objective</span>
</div>
<div class="tutorial-card-desc">
A complete, step-by-step guided notebook on engineering mRNA sequences. Learn how to combine unrestricted regulatory exploration across the 5' UTR with strict synonymous codon mutations in the Coding Sequence (CDS), ensuring the translated protein remains 100% identical. Features custom multi-input deep learning models (One-Hot, CGR, and Codon indices), TorchScript conversion, and full visualization pipelines (Sequence Logo, convergence history, and Pareto scatter plots).
</div>
<div class="tutorial-card-footer">
<span style="font-size: 0.85em; color: #64748b;">Includes full executable code cells, runtime logs, and high-resolution output figures.</span>
<a href="rna_optimization.html" target="_blank" class="tutorial-action-btn" style="color: #ffffff !important; text-decoration: none !important;">Launch Tutorial in New Tab ↗</a>
</div>
</div>

</div>
