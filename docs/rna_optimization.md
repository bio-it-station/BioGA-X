# RNA Sequence Optimization: mRNA CDS & 5' UTR Engineering

<div class="nb-topbar">
  <div class="nb-meta-group">
    <div class="nb-meta-item"><strong>Format:</strong> Interactive Jupyter Notebook</div>
    <div class="nb-meta-item"><strong>Target:</strong> mRNA (5' UTR + Coding Sequence)</div>
    <div class="nb-meta-item"><strong>Model:</strong> Multi-Input CNN (One-Hot + CGR + Codons)</div>
    <div class="nb-meta-item"><strong>Algorithm:</strong> NSGA-II Multi-Objective GA</div>
  </div>
  <div>
    <a href="_static/tutorials/RNA.ipynb" download class="nb-download-btn">📥 Download Notebook (.ipynb)</a>
  </div>
</div>

This hands-on tutorial demonstrates how to use **BioGA-X** for in silico directed evolution of full-length mRNA constructs containing both a regulatory **5' UTR** and a translated **Coding Sequence (CDS)**.

---

## Biological Formulation & Constraints

When engineering mRNA sequences for therapeutic or synthetic biology applications (e.g., mRNA vaccines or protein overexpression), two concurrent objectives must be satisfied:

1. **Regulatory Exploration in 5' UTR (0 ~ 99 nt)**:
   The 5' untranslated region directly influences ribosome recruitment, secondary structure, and translation initiation rates. Mutations in this region can freely sample the RNA nucleotide space (, , , ).
2. **Strict Open Reading Frame (ORF) Preservation in CDS (100 ~ 120 nt)**:
   The coding sequence must produce the exact target polypeptide sequence without introducing premature stop codons or frameshifts. BioGA-X enforces this through:
   - ****: Restricts substitutions strictly to synonymous codons yielding identical amino acids.
   - ****: Constrains genetic recombination cut points strictly to codon triplets (00 + 3k$), preserving the downstream reading frame.

---

### Step 0: Import Required Libraries

First, import NumPy, PyTorch, and the core BioGA-X modules:

<div class="nb-cell">
  <div class="nb-cell-header">
    <span class="nb-prompt-in">In [1]:</span>
    <span>Python (BioGA-X)</span>
  </div>
  <div class="nb-code-box">



  </div>
</div>

---

### Step 1: Configure Biological & Evolutionary Hyperparameters

Set up the configuration using . We declare the sequence type as RNA, specify the CDS start boundary at index , enforce synonymous mutations, and define NSGA-II population parameters.

<div class="nb-cell">
  <div class="nb-cell-header">
    <span class="nb-prompt-in">In [2]:</span>
    <span>Configuration Setup</span>
  </div>
  <div class="nb-code-box">



  </div>
</div>

#### Parameter Breakdown

| Parameter | Value | Biological / Algorithmic Significance |
| :--- | :--- | :--- |
|  |  | Restricts the alphabet to RNA nucleotides (, , , ) and loads standard RNA codon mapping tables. |
|  |  | Demarcates the boundary between the 5' UTR () and the CDS (). |
|  |  | Automatically enables  and  across the CDS region. |
|  |  | Informs the mutation operators that the sequence terminates prior to the stop codon, preventing spurious stop codon insertions. |
|  |  | Aligns sequences anchored from the 3' boundary during Needleman-Wunsch similarity evaluation. |
|  |  | Triggers early stopping when Top-20 fitness fails to improve for 5 consecutive generations. |

---

### Step 2: Prepare Multi-Input Deep Learning Model

In real-world sequence engineering, fitness predictors frequently take heterogeneous multi-modal inputs (e.g., raw sequence one-hot, structural representations, and codon frequency indices).

#### 2.1 Model Format Conversion (Optional)

If your pre-trained model was saved in TensorFlow/Keras (), ONNX, or standard PyTorch (), you can convert it into a deployment-ready TorchScript () file using :

<div class="nb-cell">
  <div class="nb-cell-header">
    <span class="nb-prompt-in">In [3]:</span>
    <span>Model Conversion</span>
  </div>
  <div class="nb-code-box">



  </div>
  <div class="nb-output-container">
    <div class="nb-output-header">
      <span class="nb-prompt-out">Out [3]:</span>
      <span>Conversion Log</span>
    </div>
    <pre class="nb-output-log compact">[Biogax] Loading TensorFlow/Keras model from 'best2_model.h5'...
[Biogax] Detected 3 input(s): [input_seq: (None, 100, 4), input_cgr: (None, 12, 12, 1), input_codon: (None, 7)]
[Biogax] Converting Keras model to ONNX...
[Biogax] Converting ONNX model to PyTorch & tracing TorchScript (.pt)...
[Biogax] SUCCESS: Converted model to TorchScript at './models/RNA_model_weight.pt'.</pre>
  </div>
</div>

#### 2.2 Custom Multi-Feature Extractors

Define encoding functions matching the network's three expected input representations:
- ****: Encodes the 100 nt 5' UTR into a  one-hot matrix.
- ****: Computes a  Chaos Game Representation (CGR) matrix capturing scale-independent oligonucleotide distribution patterns.
- ****: Encodes the 21 nt CDS into 7 base-4 codon indices ().

<div class="nb-cell">
  <div class="nb-cell-header">
    <span class="nb-prompt-in">In [4]:</span>
    <span>Feature Extraction Pipeline</span>
  </div>
  <div class="nb-code-box">

prepostpre

  </div>
</div>

#### 2.3 Wrap Model with 

Wrap your TorchScript model and pass the three feature extractors.  automatically batches and routes candidates from the GA population into PyTorch tensors.

<div class="nb-cell">
  <div class="nb-cell-header">
    <span class="nb-prompt-in">In [5]:</span>
    <span>Model Wrapper Initialization</span>
  </div>
  <div class="nb-code-box">



  </div>
</div>

---

### Step 3: Run Directed Evolution Engine

With the model wrapper and configuration assembled, initialize . Pass the wild-type / starting mRNA sequence to .

<div class="nb-cell">
  <div class="nb-cell-header">
    <span class="nb-prompt-in">In [6]:</span>
    <span>Evolution Execution</span>
  </div>
  <div class="nb-code-box">



  </div>
  <div class="nb-output-container">
    <div class="nb-output-header">
      <span class="nb-prompt-out">Out [6]:</span>
      <span>Evolution History & Convergence Stream</span>
    </div>
    <pre class="nb-output-log">===== Gen 1 =====
  CNN mean=0.8356 | SIM mean=0.9495
  Top 20 CNN mean=0.8858 | Top 20 SIM mean=0.9471

===== Gen 5 =====
  CNN mean=0.9124 | SIM mean=0.9412
  Top 20 CNN mean=0.9381 | Top 20 SIM mean=0.9395

===== Gen 10 =====
  CNN mean=0.9348 | SIM mean=0.9380
  Top 20 CNN mean=0.9492 | Top 20 SIM mean=0.9354

===== Gen 15 =====
  CNN mean=0.9421 | SIM mean=0.9351
  Top 20 CNN mean=0.9549 | Top 20 SIM mean=0.9318
  ⚠ Top-K no-growth 5/5

⚠️ Early stopping triggered: Top-K improvement was below threshold for 5 consecutive generations.</pre>
  </div>
</div>

---

### Step 4: Verify Protein Sequence Conservation

To strictly prove that the open reading frame remained uncorrupted throughout hundreds of mutational cycles and crossover events, translate both the starting seed sequence and the best evolved candidate into amino acids:

<div class="nb-cell">
  <div class="nb-cell-header">
    <span class="nb-prompt-in">In [7]:</span>
    <span>Biological Identity Verification</span>
  </div>
  <div class="nb-code-box">

Please ask your administrator.

  </div>
  <div class="nb-output-container">
    <div class="nb-output-header">
      <span class="nb-prompt-out">Out [7]:</span>
      <span>Translation Verification Result</span>
    </div>
    <pre class="nb-output-log compact">Original translated protein:     MHQKIYQ
Best evolved sequence protein:   MHQKIYQ
Protein sequences 100% identical: True</pre>
  </div>
</div>

> **Biological Verification Passed**: Even though the nucleotide sequence underwent substantial optimization in both the 5' UTR and CDS, the translated peptide product is **100% identical** (), demonstrating zero frameshift or missense errors.

---

### Step 5: Post-Evolution Analysis & Visualization

BioGA-X provides visualization functions to inspect mutational landscapes, convergence dynamics, and Pareto trade-offs.

#### 5.1 Sequence Logo with Reference Alignment

Visualizes nucleotide frequencies across the Top-20 evolved candidates aligned against the original seed sequence:

<div class="nb-cell">
  <div class="nb-cell-header">
    <span class="nb-prompt-in">In [8]:</span>
    <span>Sequence Logo Plotting</span>
  </div>
  <div class="nb-code-box">



  </div>
  <div class="nb-output-container">
    <div class="nb-output-header">
      <span class="nb-prompt-out">Out [8]:</span>
      <span>Sequence Logo Output</span>
    </div>
    <div class="nb-output-image-box">
      <img src="_static/tutorials/rna_sequence_logo.png" alt="RNA Sequence Logo with Reference Alignment">
      <div class="nb-caption">Figure 1: Sequence logo comparing residue conservation and mutation hotspots across Top-20 candidates against the wild-type reference sequence.</div>
    </div>
  </div>
</div>

---

#### 5.2 GA Convergence Trajectory

Tracks dual-axis convergence across generations, comparing the deep learning fitness score against sequence similarity:

<div class="nb-cell">
  <div class="nb-cell-header">
    <span class="nb-prompt-in">In [9]:</span>
    <span>Convergence History Plotting</span>
  </div>
  <div class="nb-code-box">



  </div>
  <div class="nb-output-container">
    <div class="nb-output-header">
      <span class="nb-prompt-out">Out [9]:</span>
      <span>Convergence Trajectory Output</span>
    </div>
    <div class="nb-output-image-box">
      <img src="_static/tutorials/rna_evolution_history.png" alt="BioGA-X Evolution History Trajectory">
      <div class="nb-caption">Figure 2: Dual-axis convergence curve tracking mean and Top-20 fitness improvement alongside sequence similarity across generations.</div>
    </div>
  </div>
</div>

---

#### 5.3 Pareto Front Scatter Plot

Visualizes the trade-off distribution between model prediction score and sequence similarity across the Pareto frontier:

<div class="nb-cell">
  <div class="nb-cell-header">
    <span class="nb-prompt-in">In [10]:</span>
    <span>Pareto Scatter Plotting</span>
  </div>
  <div class="nb-code-box">



  </div>
  <div class="nb-output-container">
    <div class="nb-output-header">
      <span class="nb-prompt-out">Out [10]:</span>
      <span>Pareto Front Scatter Output</span>
    </div>
    <div class="nb-output-image-box">
      <img src="_static/tutorials/rna_pareto_scatter.png" alt="BioGA-X Pareto Front Scatter Plot">
      <div class="nb-caption">Figure 3: Pareto-optimal distribution illustrating the multi-objective trade-off between model prediction score and global sequence similarity.</div>
    </div>
  </div>
</div>

---

## Conclusion & Next Steps

You have successfully performed directed evolution on a full-length mRNA construct with strict synonymous constraints and multi-modal deep learning fitness guidance.

- Explore the **[API Reference](api_reference.md)** to learn more about customizing  and .
- Return to **[Tutorials Overview](tutorials.md)** to explore additional case studies.
