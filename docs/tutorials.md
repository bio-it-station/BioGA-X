# Tutorials

```{toctree}
:maxdepth: 1
:hidden:

Protein Sequence Optimization <protein_optimization>
DNA Sequence Optimization <dna_optimization>
RNA Sequence Optimization <rna_optimization>
```

These step-by-step tutorials walk you through real biological design tasks using **BioGA-X** across **protein**, **DNA**, and **RNA** sequences. Each guide starts with the biological background, explains how to connect a pre-trained deep learning model, and shows how to inspect the evolved sequences with built-in plots.

---

## Which Tutorial Should I Start With?

| Tutorial | Sequence Type | Biological Goal | Model Used | Key BioGA-X Feature |
| :--- | :--- | :--- | :--- | :--- |
| **[Protein Optimization](protein_optimization.md)** | Protein (70 aa) | Boost chloroplast targeting of a plastid transit peptide | **PlastidTP** (1D CNN) | XAI-guided search + N-terminal `M` protection mask |
| **[DNA Optimization](dna_optimization.md)** | DNA (1500 bp) | Design a phosphate-starvation responsive plant promoter | **PlantCRE-CNN** (1D Residual CNN) | Dynamic motif formation & protection (`GAATATTC`) |
| **[RNA Optimization](rna_optimization.md)** | mRNA (121 nt) | Improve translation initiation around the `AUG` start codon | **TISE-Net** (Multi-input CNN) | Free 5' UTR tuning + 100% synonymous CDS rules |

---

## Featured Tutorials

<div class="tutorials-container">

<div class="tutorial-card featured">
<div class="tutorial-card-header">
<h3 class="tutorial-card-title">Protein Sequence Optimization: In Silico Evolution of Plastid Transit Peptides (pTP)</h3>
</div>
<div class="tutorial-badges">
<span class="tutorial-badge blue">Interactive Notebook</span>
<span class="tutorial-badge green">Protein (70 aa)</span>
<span class="tutorial-badge purple">PlastidTP Model</span>
<span class="tutorial-badge blue">Residue Masking</span>
<span class="tutorial-badge green">NSGA-II + XAI</span>
</div>
<div class="tutorial-card-desc">
Learn how to improve the chloroplast-targeting ability of a <strong>Plastid Transit Peptide (pTP)</strong> using the pre-trained <a href="https://github.com/brent88310070/PlastidTP" target="_blank">PlastidTP</a> 1D CNN classifier. You will see how BioGA-X uses Explainable AI (Integrated Gradients) to speed up evolution, locks the essential starting Methionine (<code>M</code>) with a protection mask, and balances targeting score against sequence similarity—complete with sequence logos, convergence curves, and Pareto plots.
</div>
<div class="tutorial-card-footer">
<span style="font-size: 0.85em; color: #64748b;">Includes full runnable code, evolution logs, and high-resolution figures.</span>
<a href="protein_optimization.html" target="_blank" class="tutorial-action-btn" style="color: #ffffff !important; text-decoration: none !important;">Launch Tutorial in New Tab ↗</a>
</div>
</div>

<div class="tutorial-card featured">
<div class="tutorial-card-header">
<h3 class="tutorial-card-title">DNA Sequence Optimization: Designing Synthetic Plant Promoters for Auto-Luminescence</h3>
</div>
<div class="tutorial-badges">
<span class="tutorial-badge blue">Interactive Notebook</span>
<span class="tutorial-badge green">DNA (1500 bp)</span>
<span class="tutorial-badge purple">PlantCRE-CNN Model</span>
<span class="tutorial-badge blue">Motif Formation & Protection</span>
<span class="tutorial-badge green">NSGA-II + XAI</span>
</div>
<div class="tutorial-card-desc">
Learn how to turn a low-activity plant promoter into a strong <strong>phosphate-starvation responsive promoter</strong> (useful for auto-glowing plant biosensors) using <strong>PlantCRE-CNN</strong>. You will configure BioGA-X to automatically form and protect the core binding motif (<code>GAATATTC</code>) while preserving ~94% of the natural DNA sequence—and map exactly where new motifs appear across the 1500 bp promoter.
</div>
<div class="tutorial-card-footer">
<span style="font-size: 0.85em; color: #64748b;">Includes full runnable code, evolution logs, and high-resolution figures.</span>
<a href="dna_optimization.html" target="_blank" class="tutorial-action-btn" style="color: #ffffff !important; text-decoration: none !important;">Launch Tutorial in New Tab ↗</a>
</div>
</div>

<div class="tutorial-card featured">
<div class="tutorial-card-header">
<h3 class="tutorial-card-title">RNA Sequence Optimization: Fine-Tuning mRNA Translation Initiation (5' UTR & CDS)</h3>
</div>
<div class="tutorial-badges">
<span class="tutorial-badge blue">Interactive Notebook</span>
<span class="tutorial-badge green">mRNA (121 nt)</span>
<span class="tutorial-badge purple">TISE-Net Multi-Input CNN</span>
<span class="tutorial-badge blue">Synonymous Codons</span>
<span class="tutorial-badge green">NSGA-II</span>
</div>
<div class="tutorial-card-desc">
Learn how to boost <strong>mRNA translation initiation efficiency</strong> around the <code>AUG</code> start codon using the three-branch <strong>TISE-Net</strong> model (One-Hot, Chaos Game Representation, and Codon indices). You will apply region-specific rules—letting the 5' UTR mutate freely while keeping the Coding Sequence (CDS) 100% synonymous and in-frame so the encoded protein never changes—plus TorchScript conversion and full visualization.
</div>
<div class="tutorial-card-footer">
<span style="font-size: 0.85em; color: #64748b;">Includes full runnable code, evolution logs, and high-resolution figures.</span>
<a href="rna_optimization.html" target="_blank" class="tutorial-action-btn" style="color: #ffffff !important; text-decoration: none !important;">Launch Tutorial in New Tab ↗</a>
</div>
</div>

</div>
