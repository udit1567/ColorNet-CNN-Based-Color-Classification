"""Builds paper/ColorNet_paper.pdf. Every number is read from results/ and logs/; `claim()` aborts the
build if a qualitative statement in the text is no longer supported by the measured results."""
import csv, json, sys
import numpy as np
from reportlab.platypus import FrameBreak, NextPageTemplate, Paragraph
from .config import *
from .ieee import Builder, Flush, Paper, S
from .model import CONV_SPEC, LAYERS, ColorNet

TITLE = "ColorNet: A Layer-Wise Analysis of Color Classification in a Compact Convolutional Neural Network"
AUTHOR = "Udit Maurya"

REFS = dict(
    lecun='Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, "Gradient-based learning applied to document recognition," <i>Proc. IEEE</i>, vol. 86, no. 11, pp. 2278–2324, 1998.',
    alex='A. Krizhevsky, I. Sutskever, and G. E. Hinton, "ImageNet classification with deep convolutional neural networks," <i>Commun. ACM</i>, vol. 60, no. 6, pp. 84–90, 2017.',
    zeiler='M. D. Zeiler and R. Fergus, "Visualizing and understanding convolutional networks," in <i>Proc. Eur. Conf. Comput. Vis. (ECCV)</i>, 2014, pp. 818–833.',
    gradcam='R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in <i>Proc. IEEE Int. Conf. Comput. Vis. (ICCV)</i>, 2017, pp. 618–626.',
    weijer='J. van de Weijer, C. Schmid, J. Verbeek, and D. Larlus, "Learning color names for real-world applications," <i>IEEE Trans. Image Process.</i>, vol. 18, no. 7, pp. 1512–1523, 2009.',
    berlin='B. Berlin and P. Kay, <i>Basic Color Terms: Their Universality and Evolution</i>. Berkeley, CA, USA: Univ. California Press, 1969.',
    rafegas='I. Rafegas and M. Vanrell, "Color encoding in biologically-inspired convolutional neural networks," <i>Vis. Res.</i>, vol. 151, pp. 7–17, 2018.',
    engil='M. Engilberge, E. Collins, and S. Süsstrunk, "Color representation in deep neural networks," in <i>Proc. IEEE Int. Conf. Image Process. (ICIP)</i>, 2017, pp. 2786–2790.',
    gowda='S. N. Gowda and C. Yuan, "ColorNet: Investigating the importance of color spaces for image classification," in <i>Proc. Asian Conf. Comput. Vis. (ACCV)</i>, 2018, pp. 581–596.',
    he='K. He, X. Zhang, S. Ren, and J. Sun, "Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification," in <i>Proc. IEEE Int. Conf. Comput. Vis. (ICCV)</i>, 2015, pp. 1026–1034.',
    bn='S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in <i>Proc. Int. Conf. Mach. Learn. (ICML)</i>, 2015, pp. 448–456.',
    nin='M. Lin, Q. Chen, and S. Yan, "Network in network," in <i>Proc. Int. Conf. Learn. Represent. (ICLR)</i>, 2014.',
    drop='N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, "Dropout: A simple way to prevent neural networks from overfitting," <i>J. Mach. Learn. Res.</i>, vol. 15, pp. 1929–1958, 2014.',
    adamw='I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in <i>Proc. Int. Conf. Learn. Represent. (ICLR)</i>, 2019.',
    torch='A. Paszke <i>et al.</i>, "PyTorch: An imperative style, high-performance deep learning library," in <i>Adv. Neural Inf. Process. Syst.</i>, vol. 32, 2019, pp. 8024–8035.',
    sk='F. Pedregosa <i>et al.</i>, "Scikit-learn: Machine learning in Python," <i>J. Mach. Learn. Res.</i>, vol. 12, pp. 2825–2830, 2011.',
    probe='G. Alain and Y. Bengio, "Understanding intermediate layers using linear classifier probes," <i>arXiv preprint arXiv:1610.01644</i>, 2016.',
)
REFS = {k: v.replace(' "', " “").replace(',"', ",”") for k, v in REFS.items()}

WORD = {n: w for n, w in enumerate("zero one two three four five six seven eight nine ten".split())}


def claim(ok, what):
    if not ok:
        sys.exit(f"Paper build aborted: measured results no longer support the statement: {what}")


def pct(v, d=2): return f"{100 * v:.{d}f}"
def pm(d, n=2): return f"{100 * d['mean']:.{n}f} ± {100 * d['std']:.{n}f}"


def error_stats():
    """How close, in hue, were misclassified chromatic objects to the edge of a neighbouring class?"""
    meta = {r["file"]: r for r in csv.DictReader(open(DATA / "metadata.csv"))}
    d, wrong = [], []
    for r in csv.DictReader(open(RESULTS / "test_predictions.csv")):
        if r["label"] in ("black", "white"): continue
        h = float(meta[r["file"]]["hue"]); (a, b), _, _ = HSV_RANGES[r["label"]]
        h = h - 360 if h > b + 1 else h
        d.append(min(h - a, b - h)); wrong.append(r["correct"] == "0")
    d, wrong = np.array(d), np.array(wrong)
    return dict(n=int(wrong.sum()), near=int((d[wrong] <= 5).sum()), base=float((d <= 5).mean()))


def main():
    m = json.load(open(RESULTS / "metrics.json")); R = json.load(open(RESULTS / "analysis.json"))
    runs = [json.load(open(LOGS / f"run_seed{s}.json")) for s in SEEDS]
    pri = m["seeds"][str(SEEDS[0])]; C = np.array(pri["confusion"]); nt = int(C.sum())
    CS = sum(np.array(m["seeds"][str(s)]["confusion"]) for s in SEEDS)
    P, I, G, AB, Wt = R["probe"], R["interventions"], R["gradcam"], R["ablation"], R["weights"]
    sel, base = R["selectivity"], m["baselines"]; e = error_stats()
    stages = LAYERS + ["fc1"]; tr = [P["trained"][k]["mean"] for k in stages]; rn = [P["random"][k]["mean"] for k in stages]
    npar = sum(p.numel() for p in ColorNet().parameters())
    iy, io, ir = (CLASSES.index(c) for c in ("yellow", "orange", "red"))
    warm = int(CS[iy, io] + CS[io, iy] + CS[ir, io] + CS[io, ir]); off = int(CS.sum() - np.trace(CS))
    # Hue boundaries versus the midpoint of the unlabelled gap between adjacent generator ranges.
    ring = ["red", "orange", "yellow", "green", "blue", "purple"]; HB = R["hue_boundaries"]
    dev, bnd = [], {}
    for a, b in zip(ring, ring[1:] + ring[:1]):
        hi, lo = HSV_RANGES[a][0][1], HSV_RANGES[b][0][0] + (360 if b == "red" else 0)
        got = [t[0] for s in HB for t in HB[s] if (t[1], t[2]) == (a, b)]
        claim(len(got) == len(SEEDS), "each adjacent hue pair has exactly one decision boundary")
        claim(all(hi - 1 <= g <= lo + 1 for g in got), "hue boundaries fall in the gaps between generator ranges")
        bnd[a, b] = np.mean(got); dev += [abs(g - (hi + lo) / 2) for g in got]
    claim(all(len(v) == 6 for v in HB.values()), "six hue boundaries per seed")

    best = max(base, key=base.get)
    claim(m["accuracy"]["mean"] > base[best] + .03, "CNN clearly exceeds the baselines")
    claim(warm / off > .7, "errors concentrate in red/orange/yellow")
    claim(e["near"] / e["n"] > 2 * e["base"], "errors lie near hue boundaries")
    claim(abs(tr[0] - rn[0]) < .02, "Conv1 probe is equal to the random control")
    claim(all(np.diff(tr) > 0) and tr[1] - rn[1] > .05, "trained probe accuracy rises monotonically")
    claim(rn[4] < rn[2], "random network probes decline after Conv3")
    c0, c1 = R["conv1"]["init"], R["conv1"]["trained"]
    claim(abs(c0["chroma"]["mean"] - c1["chroma"]["mean"]) < .02, "chromatic energy unchanged")
    claim(c1["dc"]["mean"] > 2 * c0["dc"]["mean"], "uniform energy increases")
    claim(sel["conv4"]["mean"] > 1.4 * sel["conv3"]["mean"] and sel["conv1"]["mean"] < sel["conv2"]["mean"] < sel["conv3"]["mean"], "selectivity rises to Conv4")
    claim(sel["fc1"]["mean"] < sel["conv4"]["mean"], "selectivity does not rise further at FC1")
    ins = [G[k]["inside"] for k in LAYERS]
    claim(all(np.diff(ins) < 0) and ins[-1] > G["mask_area"], "Grad-CAM share falls with depth but exceeds area")
    half = [AB[k]["half_acc"]["mean"] for k in stages]
    claim(all(np.diff(half) > 0), "robustness to channel removal rises with depth")
    rel = [Wt[k]["rel_change"] for k in stages + ["fc2"]]
    claim(max(rel[:2]) < min(rel[2:]) and rel[-1] == max(rel), "later layers change most")
    GR = R["gray_recall"]; chrom = np.mean([GR[c] for c in ring])
    claim(GR["black"] > .95 and GR["white"] > .95 and chrom < .1, "grayscale recall pattern")
    ig, ish, ibg, iob = (I[k] for k in list(I)[1:])
    claim(ibg["mean"] >= I["Unmodified"]["mean"] - .005 and iob["mean"] < .15 and ish["mean"] < .5, "intervention pattern")
    f1 = pri["f1"]; worst = sorted(range(8), key=lambda i: f1[i])[:2]
    claim(set(worst) == {iy, io}, "yellow and orange are the weakest classes")

    B = Builder(REFS, VIS / "paper")
    B.abstract(f"""<i>Abstract</i>—Color is among the first attributes extracted by a convolutional neural network (CNN), yet
    the manner in which successive layers convert raw channel intensities into categorical color decisions is seldom examined in
    isolation. This paper presents ColorNet, a compact CNN with {npar:,} trainable parameters, trained to assign images to one of
    eight color classes. A synthetic dataset of {sum(SPLITS.values()) * 8:,} images is introduced in which object color determines
    the label while shape, position, background, illumination, color cast, noise, and distractor objects vary independently.
    Across {WORD[len(SEEDS)]} independent training runs, ColorNet attains a test accuracy of {pm(m['accuracy'])}%, compared with
    {pct(base[best])}% for the strongest histogram-based baseline. Filter statistics, feature maps, hue tuning curves, linear probes,
    channel ablation, and Grad-CAM activation maps are then used to characterize each layer. The first layer is found
    to be no more linearly informative than random filters; the benefit of learning emerges from the second layer onward, and class
    selectivity rises most sharply at the fourth. The remaining errors are concentrated at the red–orange–yellow boundaries.""")
    B.abstract("""<i>Keywords</i>—color classification, convolutional neural networks, feature visualization, Grad-CAM,
    interpretability, linear probes, synthetic data""")

    B.h1("Introduction")
    B.p("""Convolutional neural networks learn hierarchical image representations directly from data {cite:lecun,alex}. Visualization
    studies have established that early layers respond to edges and colors, whereas deeper layers respond to increasingly complex
    patterns {cite:zeiler}. In natural-image benchmarks, however, color is entangled with texture, shape, and context, which makes it
    difficult to determine how color information as such is transformed from layer to layer.""")
    B.p("""Color categorization is itself a non-trivial problem. Human languages partition a continuous color space into a small set of
    basic terms {cite:berlin}, and computational models must learn comparable category boundaries under varying illumination
    {cite:weijer}. The problem therefore offers a controlled setting in which the ground-truth generating factor of every label is known
    and the internal representation of a network can be compared with it.""")
    B.h2("Problem Statement")
    B.p("""Given an RGB image containing one dominant object, the task is to predict the color class of that object among red, blue,
    green, yellow, orange, purple, black, and white, irrespective of its shape, position, and background, and of any smaller object
    of a different color. The accompanying analytical question is what each layer of the trained network contributes to that
    decision.""")
    B.h2("Contributions")
    B.p("""The contributions are threefold: (i) a reproducible synthetic dataset with recorded generative factors; (ii) a compact
    CNN evaluated over multiple random seeds and against non-convolutional baselines; and (iii) a layer-wise analysis in which
    qualitative visualizations are paired with quantitative controls, including untrained networks.""")
    B.h1("Related Work")
    B.p("""Zeiler and Fergus {cite:zeiler} introduced deconvolutional visualization of intermediate features, and Grad-CAM
    {cite:gradcam} generalized class activation mapping to arbitrary convolutional architectures. Alain and Bengio {cite:probe}
    proposed linear probes to measure the linear separability of intermediate representations. With regard to color,
    Rafegas and Vanrell {cite:rafegas} quantified the color selectivity of individual neurons in a trained CNN, and Engilberge
    <i>et al.</i> {cite:engil} examined color-sensitive units across the depth of deep networks. Van de Weijer <i>et al.</i>
    {cite:weijer} learned color names from real-world images. Gowda and Yuan {cite:gowda} used the name ColorNet for a
    network that combines several color spaces for general image classification; the present work is unrelated to that
    architecture and addresses color as the target rather than as an input representation.""")

    B.h1("Synthetic Dataset Generation")
    B.h2("Color Classes")
    B.p("""Each class is defined by a region of the hue, saturation, and value (HSV) space, listed in {tab:classes}. Foreground
    colors are drawn uniformly from the corresponding region. Adjacent hue ranges are separated by gaps, the narrowest being the 4° gaps
    on either side of orange; the unassigned hues permit the learned decision boundaries to be examined in Section VI.""")
    rows = [["Class", "Hue (deg)", "Saturation", "Value"]]
    for c in CLASSES:
        h, s, v = HSV_RANGES[c]
        rows.append([c.capitalize(), f"{h[0] % 360 if h[0] < 0 else h[0]}–{h[1]}", f"{s[0]:.2f}–{s[1]:.2f}", f"{v[0]:.2f}–{v[1]:.2f}"])
    B.table("classes", "HSV Sampling Ranges of the Color Classes", rows, [1, 1.1, 1.2, 1.2])
    B.h2("Image Synthesis")
    B.p(f"""Every {IMG} × {IMG} image contains one target object whose shape is selected from eight types (circle, ellipse, square,
    rectangle, triangle, pentagon, star, and ring) with random size, orientation, and position. The background is a low-saturation
    color with smooth random texture. With probability {P_DISTRACTOR:.1f}, a smaller distractor object in a different class color is
    placed near the image border, beneath the target. Global color statistics are consequently insufficient to determine the label in general.""")
    B.p("Acquisition effects are then applied. The observed image is modeled as")
    B.eq(r"I_c(\mathbf{p}) = \left[\,k * \left(g(\mathbf{p})\, a_c\, J_c(\mathbf{p})\right)\right] + \eta_c(\mathbf{p})")
    B.p(f"""where <i>J<sub>c</sub></i> is the rendered channel <i>c</i> at pixel <b>p</b>, <i>g</i> is a linear illumination ramp with
    end-point gains in [{ILLUM[0]:.2f}, {ILLUM[1]:.2f}], <i>a<sub>c</sub></i> is a channel gain in [{1-CAST:.2f}, {1+CAST:.2f}] that
    simulates color cast, <i>k</i> is a Gaussian blur kernel, and <i>η<sub>c</sub></i> is Gaussian noise with standard deviation of up
    to {NOISE[1]:.2f}. Intensities are clipped to the valid range. {{fig:samples}} presents one example per class. Because this
    document is monochrome, the three color planes are shown separately; color is legible as the relative brightness of an object
    across the planes.""")
    B.figure("samples", "samples", "One test image per class, shown as luminance and as separate red (R), green (G), and blue (B) planes. A red object, for example, is bright only in the R plane, whereas a yellow object is bright in both R and G.", True)
    B.h2("Partitioning and Preprocessing")
    B.p(f"""The dataset comprises {SPLITS['train']*8:,} training, {SPLITS['val']*8:,} validation, and {SPLITS['test']*8:,} test images,
    balanced across classes. The partitions are generated from separate random seeds, and a hash comparison confirmed that no image is duplicated.
    Inputs are standardized with the channel means and standard deviations of the training partition. Augmentation is restricted
    to flips and transpositions. Color jitter is deliberately omitted because it would alter the attribute that defines the label.""")

    B.h1("Network Architecture")
    B.p(f"""The architecture is illustrated in {{fig:arch}} and specified in {{tab:arch}}. Four convolutional blocks are each composed of a convolution
    without bias, batch normalization {{cite:bn}}, and a rectified linear unit (ReLU):""")
    B.eq(r"\mathbf{h}_l = \max\left(0,\ \mathrm{BN}(\mathbf{W}_l * \mathbf{h}_{l-1})\right)")
    B.p("""The first three blocks are followed by 2 × 2 max pooling. The output of the fourth block is reduced by global average pooling
    (GAP) {cite:nin}, which discards position and is therefore suited to a label that does not depend on location. Two fully connected
    (FC) layers, separated by dropout {cite:drop}, produce the class scores. Convolutional weights are initialized as proposed by
    He <i>et al.</i> {cite:he}.""")
    B.figure("arch", "architecture", "ColorNet architecture. Output dimensions (channels × height × width) are given below each stage.", True)
    rows, sz, rf, j = [["Layer", "Kernel", "Output", "Recep. field", "Param."]], IMG, 1, 1
    for i, (a, o, k) in enumerate(CONV_SPEC):
        rf += (k - 1) * j
        rows.append([f"Conv{i+1} + BN", f"{k} × {k}", f"{o} × {sz} × {sz}", f"{rf} × {rf}", f"{a*o*k*k + 2*o:,}"])
        if i < 3: rf += j; j *= 2; sz //= 2
    rows += [["GAP", "–", "64", "Global", "0"], ["FC1", "–", "64", "Global", f"{64*65:,}"], ["FC2", "–", "8", "Global", f"{8*65:,}"], ["Total", "", "", "", f"{npar:,}"]]
    B.table("arch", "Layer Specification of ColorNet", rows, [1.25, .8, 1.3, 1.2, .9])
    B.p("""The roles anticipated for the layers follow from their receptive fields. Conv1 computes local weighted sums of the color
    channels; Conv2 and Conv3 combine these responses nonlinearly over progressively larger neighborhoods; Conv4 integrates evidence at the
    scale of an entire object; and the FC layers map the pooled evidence to classes. Sections VI and VII test
    these expectations.""")

    B.h1("Training Configuration")
    B.p(f"""Training minimizes the cross-entropy loss""")
    B.eq(r"\mathcal{L} = -\dfrac{1}{N}\sum_{n=1}^{N} \log \dfrac{\exp(z_{n,y_n})}{\sum_{j=1}^{8}\exp(z_{n,j})}")
    B.p(f"""where <i>z<sub>n,j</sub></i> is the score of class <i>j</i> for sample <i>n</i> and <i>y<sub>n</sub></i> is the true label.
    The AdamW optimizer {{cite:adamw}} is employed with cosine learning-rate decay. {{tab:hyper}} lists the hyperparameters, which were fixed in
    advance; no hyperparameter search was conducted. The checkpoint with the lowest validation loss is retained, and the test
    partition is used only for final evaluation and analysis.""")
    B.table("hyper", "Training Hyperparameters", [["Parameter", "Setting"], ["Optimizer", "AdamW"], ["Initial learning rate", f"{LR:g}"],
        ["Schedule", "Cosine decay to zero"], ["Weight decay", "0.0001"], ["Batch size", BATCH], ["Epochs", EPOCHS], ["Dropout rate", DROPOUT],
        ["Model selection", "Minimum validation loss"], ["Random seeds", ", ".join(map(str, SEEDS))]], [1, 1.2])
    be = [r["best_epoch"] for r in runs]
    B.p(f"""The implementation uses PyTorch {{cite:torch}} version {runs[0]['torch']} on an Apple M4 processor with the Metal backend. Training is
    repeated with {WORD[len(SEEDS)]} seeds that govern initialization, sample order, augmentation, and dropout. The first seed was designated the primary
    model before training, and all visualizations refer to it. Results over seeds are reported as mean ± sample standard deviation.""")

    B.h1("Experimental Results")
    B.h2("Classification Performance")
    B.p(f"""The learning curves are shown in {{fig:curves}}. Validation loss follows training loss closely, and the
    selected checkpoints occur between epochs {min(be)} and {max(be)}. No substantial overfitting is observed.""")
    B.figure("curves", "curves", f"Training and validation loss (logarithmic scale) and accuracy. Lines denote the primary model; shaded bands span the minimum and maximum over {WORD[len(SEEDS)]} seeds. Training values are measured with dropout and augmentation active.")
    B.p(f"""Test performance is summarized in {{tab:overall}}. ColorNet achieves {pm(m['accuracy'])}% accuracy over the seeds, and the primary
    model achieves {pct(pri['accuracy'])}% ({np.trace(C):,} of {nt:,} images). Three baselines implemented with scikit-learn {{cite:sk}}
    operate on global color statistics. The mean RGB value yields only {pct(base['Mean RGB + logistic regression'])}%, and a
    64-bin RGB histogram with a random forest yields {pct(base[best])}%. A large part of the task is therefore
    solvable from color distributions alone, while the remaining improvement of {100*(m['accuracy']['mean']-base[best]):.1f} percentage points is obtained
    by the CNN, which can associate color with spatial extent.""")
    B.table("overall", "Test Performance of ColorNet and Baselines", [["Method", "Accuracy (%)", "Macro F1 (%)"]] +
            [[k, pct(v), "–"] for k, v in base.items()] + [["ColorNet, primary model", pct(pri["accuracy"]), pct(pri["macro_f1"])],
            [f"ColorNet, {len(SEEDS)} seeds", pm(m["accuracy"]), pm(m["macro_f1"])]], [2, 1.1, 1.1])
    B.p(f"""Per-class metrics are given in {{tab:perclass}}. Orange and yellow are the weakest classes, with F1 scores of {pct(f1[io])}% and
    {pct(f1[iy])}%, respectively.""")
    B.table("perclass", "Per-Class Test Metrics of the Primary Model (%)", [["Class", "Precision", "Recall", "F1"]] +
            [[c.capitalize(), pct(pri["precision"][i]), pct(pri["recall"][i]), pct(f1[i])] for i, c in enumerate(CLASSES)], [1, 1, 1, 1])
    B.h2("Error Analysis")
    B.p(f"""The confusion matrix in {{fig:confusion}} shows that the errors are highly structured. Summed over all seeds, {warm} of {off} errors
    ({pct(warm/off, 1)}%) are confusions between yellow and orange or between orange and red. Of the {e['n']} chromatic objects misclassified by the primary
    model, {e['near']} have a true hue within 5° of the edge of their class range, whereas only {pct(e['base'], 1)}% of all chromatic test objects
    do. Since the simulated color cast can shift the observed hue by several degrees, some of these cases are likely to be intrinsically ambiguous. A secondary group
    of errors involves dark or pale objects whose residual tint is interpreted as chromatic.""")
    B.figure("confusion", "confusion", "Confusion matrix of the primary model on the test partition (150 images per class). Shading follows the square root of the row-normalized frequency so that rare errors remain visible.")
    B.h2("Learned Hue Boundaries")
    B.p(f"""The network was presented with noise-free discs of varying hue on a mid-gray background. As shown in {{fig:hueresp}}, the class
    probabilities form plateaus separated by steep transitions. All {WORD[len(SEEDS)]} networks place exactly six boundaries on the hue circle, each within (or no more than 1° outside)
    the unlabeled gap between adjacent generator ranges, at a mean distance of {np.mean(dev):.1f}° from the gap midpoint. For instance, the mean
    red–orange boundary lies at {bnd['red','orange']:.1f}° and the green–blue boundary at {bnd['green','blue']:.1f}°. The largest departure is
    observed at the yellow–green transition ({bnd['yellow','green']:.1f}°), which lies at the green end of its gap.""")
    claim(abs(bnd["yellow", "green"] - 74) == max(abs(v - (HSV_RANGES[a][0][1] + HSV_RANGES[b][0][0] + (360 if b == "red" else 0)) / 2) for (a, b), v in bnd.items()) and bnd["yellow", "green"] > 78, "yellow-green has the largest departure")
    B.figure("hueresp", "hue_response", "Class probabilities of the primary model as a function of stimulus hue (saturation 0.85, value 0.90). Bars mark the hue ranges from which the training colors were drawn.")
    B.h2("Input Interventions")
    D = R["distractor"]
    B.p(f"""{{tab:interv}} reports the accuracy under controlled modifications of the test images, without retraining. Removing chromatic information reduces accuracy to
    {pct(ig['mean'])}%; for the primary model, recall remains {pct(GR['black'],0)}% for black and {pct(GR['white'],0)}% for white but averages {pct(chrom,1)}% over the six chromatic classes. For
    the chromatic classes, the decision thus depends on chromatic content rather than on luminance or shape. Replacing the background with uniform gray does not reduce accuracy, whereas
    replacing the object reduces it to near the chance level of 12.5%. Shuffling the pixels, which preserves the color
    histogram exactly, reduces accuracy to {pct(ish['mean'])}%, indicating that the network requires spatially coherent color
    regions. These modified images lie outside the training distribution, and the values should accordingly be read as measures of reliance rather
    than of attainable performance. On unmodified images, accuracy is {pct(D['present']['mean'])}% with a distractor and {pct(D['absent']['mean'])}% without.""")
    B.table("interv", "Accuracy Under Input Interventions", [["Test input", "Accuracy (%)"]] + [[k, pm(v)] for k, v in I.items()], [1.5, 1])

    B.h1("Analysis of Learned Representations")
    B.h2("First-Layer Filters")
    B.p(f"""The learned Conv1 kernels are displayed by color plane in {{fig:filters}}. Many exhibit opposite signs in different planes,
    so that they respond to differences between channels rather than to overall intensity. To determine whether this property is learned,
    the energy of each kernel was decomposed into an achromatic part, along the direction (1, 1, 1) in RGB space, and a chromatic
    remainder:""")
    B.eq(r"\chi = 1 - \dfrac{\sum_{\mathbf{p}}\left(\sum_c w_c(\mathbf{p})\right)^2 / 3}{\sum_{\mathbf{p}}\sum_c w_c(\mathbf{p})^2}")
    B.p(f"""An isotropic random kernel has an expected value of 2/3. The mean chromatic fraction is {c0['chroma']['mean']:.3f} before training and
    {c1['chroma']['mean']:.3f} after it. Color opponency in this layer is consequently inherited from random
    initialization and is not amplified by learning. What does change is spatial structure: the share of energy in the spatially
    uniform component rises from {c0['dc']['mean']:.3f} to {c1['dc']['mean']:.3f}. The kernels become better suited to averaging color over a
    neighborhood, which would also be expected to suppress pixel noise.""")
    B.figure("filters", "conv1_filters", "Learned Conv1 kernels (5 × 5) of the primary model, separated into R, G, and B planes and ordered by decreasing chromatic fraction. Mid-gray denotes zero, white positive, and black negative weights; each kernel is scaled individually. Numbers identify channels.")
    B.h2("Weight Distributions")
    B.p(f"""{{fig:hist}} compares the weights before and after training. The relative change ||<b>W</b> − <b>W</b><sub>0</sub>|| / ||<b>W</b><sub>0</sub>||
    is {rel[0]:.2f} for Conv1, {rel[1]:.2f} for Conv2, {rel[2]:.2f} for Conv3, {rel[3]:.2f} for Conv4, {rel[4]:.2f} for FC1, and {rel[5]:.2f}
    for FC2. Training therefore modifies the later layers considerably more than the early ones, in relative terms.""")
    B.figure("hist", "weight_hist", "Distributions of the weights of each layer at initialization (outline) and after training (shaded).")
    B.h2("Feature Maps")
    B.p("""Representative feature maps appear in {fig:maps}. Conv1 maps retain the full resolution of the input and separate the
    object from the background wherever their projections onto the kernel differ. Conv2 and Conv3 maps
    contain both filled object regions and contours. Conv4 maps are coarse and no longer
    delineate the object; at this stage the identity of the active channels, rather than the spatial pattern, conveys the class.""")
    B.figure("maps", "feature_maps", "Feature maps of the primary model for three test images. For each layer, the four channels with the highest mean activation are shown, scaled individually; numbers identify channels.", True)
    B.h2("Hue Tuning and Class Selectivity")
    HW = R["hue_width"]
    B.p(f"""{{fig:tuning}} shows the response of every active channel to discs of varying hue. Conv1 channels respond over broad and
    smooth ranges, as expected of a rectified linear projection. In deeper convolutional layers the tuning becomes narrower: the mean proportion of the hue circle over which a
    channel exceeds half of its maximum falls from {pct(HW['conv1']['frac_above_half'],1)}% in Conv1 to {pct(HW['conv4']['frac_above_half'],1)}% in Conv4. It widens to {pct(HW['fc1']['frac_above_half'],1)}% in
    FC1, where responses take the form of plateaus that span entire categories.""")
    claim(HW["conv4"]["frac_above_half"] == min(HW[k]["frac_above_half"] for k in stages) and HW["fc1"]["frac_above_half"] > HW["conv3"]["frac_above_half"], "hue tuning narrows to Conv4 and widens at FC1")
    B.figure("tuning", "hue_tuning", "Hue tuning of the active channels in each layer. Each row is one channel, normalized to its maximum and ordered by preferred hue; darker shading denotes a stronger response.")
    B.p("""Selectivity on the test images is measured for each channel as""")
    B.eq(r"s = \dfrac{\mu_{\max} - \mu_{\mathrm{rest}}}{\mu_{\max} + \mu_{\mathrm{rest}}}")
    B.p(f"""where <i>μ</i><sub>max</sub> is the mean activation for the preferred class and <i>μ</i><sub>rest</sub> is the average over the remaining
    classes. The mean index increases from {sel['conv1']['mean']:.2f} in Conv1 to {sel['conv3']['mean']:.2f} in Conv3 and then rises sharply to {sel['conv4']['mean']:.2f} in Conv4.
    The class-averaged activations in {{fig:means}} show the same progression from distributed to nearly class-specific responses.""")
    B.figure("means", "class_means", "Mean activation of each channel for each class on the test images, normalized per channel. Columns are channels, grouped by preferred class; darker shading denotes a stronger response.")
    B.h2("Activation Maps")
    B.p(f"""Grad-CAM {{cite:gradcam}} was computed at each convolutional layer with respect to the predicted class, as illustrated in {{fig:cam}}. The
    share of map energy that falls inside the object mask is {pct(ins[0],1)}% at Conv1, {pct(ins[1],1)}% at Conv2, {pct(ins[2],1)}% at Conv3, and {pct(ins[3],1)}% at Conv4,
    whereas the object covers {pct(G['mask_area'],1)}% of the image on average. All layers thus emphasize the object, but localization weakens with
    depth. The effect is attributable in part to the 8 × 8 resolution and 40-pixel receptive field of Conv4, whose units collect object evidence from surrounding positions.
    Grad-CAM averages gradients spatially and is less reliable in early layers: at Conv2, the map was identically zero for {nt - G['conv2']['n']} of {nt:,} images, which were excluded from the average.""")
    B.figure("cam", "gradcam", "Grad-CAM maps for the predicted class at each convolutional layer, scaled individually. Brighter regions contribute more strongly. Fully black panels denote maps that vanish after rectification.")

    B.h1("Discussion: Influence of Individual Layers")
    B.p("""The contribution of each layer was quantified in two further ways. First, a logistic-regression probe {cite:probe} was trained on the
    spatially averaged activations of each layer. The procedure was repeated for untrained networks whose batch-normalization statistics had
    been calibrated on training images. Second, half of the channels in a layer were replaced by their mean activation, over 20 random selections.
    The results are presented in {fig:probes} and {tab:layers}.""")
    B.figure("probes", "probes", f"Accuracy of linear probes on the spatially averaged activations of each layer, for trained networks and for networks with random weights (mean and standard deviation over {WORD[len(SEEDS)]} seeds).")
    lab = ["Conv1", "Conv2", "Conv3", "Conv4", "FC1"]
    B.table("layers", "Layer-Wise Summary", [["Layer", "Probe, trained (%)", "Probe, random (%)", "Select. index", "Half ablated (%)", "CAM in object (%)"]] +
            [[l, pct(tr[i], 1), pct(rn[i], 1), f"{sel[k]['mean']:.2f}", pct(half[i], 1), pct(ins[i], 1) if i < 4 else "–"] for i, (l, k) in enumerate(zip(lab, stages))],
            [.8, 1, 1, .85, 1, 1.1])
    B.p(f"""<i>Conv1: color projection.</i> The probe accuracy of the trained layer ({pct(tr[0],1)}%) is indistinguishable from that of random filters ({pct(rn[0],1)}%). A
    set of random projections already spans the RGB color space, and learning adds little linearly accessible class information. The layer is
    nevertheless essential to the network: with half of its 16 channels ablated, accuracy falls to {pct(half[0],1)}%, the lowest value of any layer.""")
    B.p(f"""<i>Conv2 and Conv3: nonlinear color features.</i> The advantage of training first appears in Conv2, where probe accuracy exceeds the random
    control by {100*(tr[1]-rn[1]):.1f} percentage points, and by Conv3 it reaches {pct(tr[2],1)}%. Hue categories are not linearly separable in RGB when brightness and
    saturation vary, and these layers appear to supply the required nonlinear combinations of channel differences.""")
    B.p(f"""<i>Conv4: categorical and redundant code.</i> Probe accuracy increases only slightly, to {pct(tr[3],1)}%, but selectivity increases markedly.
    Ablating half of the channels reduces accuracy only to {pct(half[3],1)}%, and no single channel accounts for more than {100*AB['conv4']['max_drop']:.1f} percentage
    points. The color category is thus represented redundantly.""")
    B.p(f"""<i>FC layers: decision.</i> FC1 adds little further separability ({pct(tr[4],1)}%), and FC2 maps its plateau-like responses to class scores.
    In untrained networks, by contrast, probe accuracy declines after Conv3, which indicates that the gains in the deeper layers
    result from learning rather than from depth alone.""")
    B.h2("Limitations")
    B.p("""Several limitations should be noted. The images are synthetic, and performance on photographs has not been measured. The class boundaries are
    prescribed by the generator and do not represent human color naming. Probes on layers of different width are not strictly
    comparable, since Conv1 has 16 channels and Conv4 has 64; the comparison with random networks of equal width is
    unaffected. The ablation results are subject to the same caveat. Spatial averaging before probing also removes information that later layers can exploit. Finally, the weight, tuning, ablation, and Grad-CAM analyses describe the
    primary model only, except where a value over seeds is stated, and a single architecture was examined.""")

    B.h1("Conclusion and Future Scope")
    B.p(f"""A compact CNN was trained to classify eight colors under controlled nuisance variation and reached {pm(m['accuracy'])}% test accuracy,
    exceeding histogram-based baselines. The layer-wise analysis indicates a clear division of labor. The first layer provides a color projection
    that is no more informative than a random one, the intermediate layers construct nonlinear hue features, the fourth layer forms a
    selective and redundant categorical code, and the fully connected layers convert it into a decision. The remaining errors lie predominantly at
    the red–orange–yellow boundaries.""")
    B.p("""Future work may evaluate transfer to natural photographs and to human color-naming data, compare alternative input color spaces, incorporate
    stronger illuminant variation to study color constancy, and extend the analysis to soft labels that express the ambiguity of
    colors near category boundaries.""")
    B.references()

    PAPER.mkdir(exist_ok=True)
    out = PAPER / "ColorNet_paper.pdf"
    head = [Paragraph(TITLE, S["title"]), Paragraph(AUTHOR, S["author"])]
    doc = Paper(str(out), head, title=TITLE, author=AUTHOR, subject="Color classification with a CNN")
    doc.build(head + [NextPageTemplate("body"), FrameBreak()] + B.story)
    assert not doc.pending and not doc.wides, "unplaced floats"
    print(f"wrote {out} ({doc.page} pages)")


if __name__ == "__main__":
    main()
