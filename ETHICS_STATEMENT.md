# Ethics Statement — draft for manuscript + reviewer response

Reviewer comment addressed: request for a dedicated ethics subsection covering ethical
approval, IRB review/exemption, de-identification, secondary-use permission, and
informed-consent status of the original data collection.

> **Before submitting, resolve every `[VERIFY]` marker below.** Each one is a factual
> claim about the upstream dataset that must be checked against the dataset's own
> landing page and source publication — it cannot be established from the image files
> in this repository. Do not submit a statement asserting an approval, consent, or
> licence condition you have not personally confirmed.

---

## Section text (paste into the manuscript)

### Ethical Considerations

**Data provenance.** This study did not involve any prospective recruitment of human
participants, and no new imaging data were acquired by the authors. All analyses were
performed exclusively on a publicly available, fully de-identified secondary dataset:
the *Brain Tumor Classification (MRI)* dataset released on Kaggle by Bhuvaji et al.
(2020) [VERIFY: confirm the author list, version, and DOI/accession URL exactly as the
repository states them, and cite accordingly]. The dataset comprises 2,870 T1-weighted
contrast-enhanced brain MRI slices distributed across four diagnostic categories:
glioma (n = 826), meningioma (n = 822), pituitary tumour (n = 827), and no tumour
(n = 395). [VERIFY: this Kaggle release is itself an aggregation of earlier public
collections; confirm the upstream sources named on the dataset page — commonly reported
as the figshare brain tumour dataset of Cheng et al. for the three tumour classes, and a
separate public collection for the tumour-free class — and cite the upstream sources in
addition to the Kaggle release.]

**Ethical approval and waiver justification.** Formal review by an institutional review
board or research ethics committee was not sought for the present work, and the authors
consider it not to have been required. The study meets the standard criteria for
exemption from human-subjects review, in that it constitutes secondary analysis of
data that (i) are already in the public domain, (ii) contain no direct or indirect
identifiers, and (iii) were obtained without any interaction or intervention with the
individuals concerned. Under [VERIFY: name the governing framework applicable to your
institution and country — e.g. the relevant national research-ethics regulation, or the
institutional policy on secondary use of anonymised public data], research on
publicly available, non-identifiable information does not constitute human-subjects
research and is therefore exempt from review. [VERIFY: if your institution issued a
formal exemption determination, a waiver of consent, or a written confirmation that
review was not required, state the issuing body and reference number here. If your
institution requires such a determination even for exempt work and you have not obtained
one, obtain it before submission rather than asserting exemption.]

**De-identification.** The dataset is distributed as individual two-dimensional image
files in JPEG format, stripped of DICOM metadata. Consequently the images carry no
patient names, medical record numbers, institutional identifiers, acquisition dates, or
scanner-level header information, and no facial or craniofacial surface data are present
that could support surface-rendering re-identification of the kind possible with
volumetric head MRI. The authors received no key, code, or linkage file that would
permit re-identification, and made no attempt to re-identify any individual. [VERIFY:
confirm by inspection that no burned-in text annotations identifying a patient or
institution are visible in any image used.]

**Informed consent in the original collection.** Because the data were obtained as a
de-identified public release, the authors had no contact with the individuals whose
scans are represented and were not in a position to obtain consent. The consent
arrangements governing the original clinical acquisition are documented, if at all, by
the primary data collectors rather than by the present authors. [VERIFY: consult the
upstream source publication and state its position explicitly — e.g. that the original
collection was approved by the named institutional ethics committee and that informed
consent was obtained or formally waived. If the upstream release does not document its
consent status, say so plainly: "The public release does not document the
informed-consent arrangements of the original acquisition; the authors were therefore
unable to verify them independently." An honest acknowledgement of this gap is
acceptable to reviewers, whereas an unsupported assertion of consent is not.]

**Permission for secondary research use.** The dataset is distributed for open research
use under [VERIFY: state the exact licence shown on the dataset page, e.g. CC0 1.0
Universal or CC BY 4.0, and reproduce its name precisely]. The present use — non-
commercial methodological research with attribution to the original release — falls
within the terms of that licence. No redistribution of the underlying images is
undertaken by this work.

**Clinical scope.** The models reported here were developed and evaluated solely as a
methodological investigation. They were not deployed in any clinical workflow, were not
used to inform the care of any patient, and are not presented as a diagnostic device.
[Optional, recommended if not already stated elsewhere: note that the grouping of slices
into per-subject sequences described in Section [X] is an algorithmic construction over
the flat public image set rather than a recovery of true subject identity, since the
public release does not carry subject-level keys.]

**Declaration.** All procedures performed in this study complied with the ethical
standards of the Declaration of Helsinki and its later amendments. The authors declare
no conflict of interest.

---

## Notes on the last paragraph

The bracketed sentence about sequence construction is optional but strongly advised.
This project builds its "patients" by chunking the sorted per-class file list into
groups of ten slices (`preprocessing/create_synthetic_patients.py`), which means a
"patient" is a filename artefact and not a recovered clinical subject. A reviewer
scrutinising ethics and provenance is likely to also probe how subject-level splits were
possible from a flat public image set. Stating the construction plainly in the ethics
subsection pre-empts a second round of questions and is consistent with how the
limitation should already be described in the methods and limitations sections.

## Suggested reply to the reviewer

> We thank the reviewer for raising this important point. The study used exclusively a
> publicly available, fully de-identified secondary imaging dataset, and no new data
> were collected from human participants. We have added a dedicated "Ethical
> Considerations" subsection (Section [X]) that states the provenance and licensing of
> the dataset, explains why institutional review was not required for secondary analysis
> of non-identifiable public data, describes the de-identification status of the images,
> and clarifies what is and is not documented regarding informed consent in the original
> acquisition. We have also made explicit that we had no means of re-identifying any
> individual and made no attempt to do so.
