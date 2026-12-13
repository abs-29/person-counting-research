# PersonCount reports

- [IEEE paper draft (PDF)](ieee/PersonCount_IEEE_Paper_Draft.pdf) · [Editable DOCX](ieee/PersonCount_IEEE_Paper_Draft.docx) · [Manuscript source](../research/report_build/manuscript.txt)
- [Project proposal (PDF)](proposal/PersonCount_Project_Proposal.pdf) · [Editable DOCX](proposal/PersonCount_Project_Proposal.docx)
- [VLM literature review (PDF)](literature/Literature_Review_VLM_Person_Counting.pdf) · [Literature review comparison table (PDF)](literature/VLM_Literature_Review_Table.pdf)
- [Student research report (PDF)](research_report_simple.pdf) · [Editable DOCX](research_report_simple.docx) · [Markdown](research_report_simple.md)

The IEEE draft reports results from the held-out counting experiment and a replay
of the current browser merge rule using saved native ONNX detections. The
[experiment summaries and training log](../verification/ieee-paper/) document the
reported split sizes and metrics. The paper's author details and the proposal's
submission details are editable placeholders.

The simple report's [source manifest](simple_report_sources.json) and
[visual QA](simple_report_qa.json) document the earlier 23 November detail report.

## Report sources

Install the [report dependencies](../research/Person_Counting_Research/requirements-report.txt).
Run these commands from the repository root. Generated files go under the
ignored `tmp/` directory.

```sh
python research/Person_Counting_Research/src/generate_simplified_report.py
python research/report_build/build_ieee_paper.py
python research/report_build/build_proposal.py
python research/report_build/format_proposal.py
```

The IEEE build draws its figure using the Times New Roman fonts in
`C:/Windows/Fonts`. Open the resulting DOCX in Word or LibreOffice to export it
to PDF.
