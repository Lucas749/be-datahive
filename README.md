# BE-dataHIVE 
BE-dataHIVE is a mySQL base editing database. The database can be access via our website [be-datahive.com](https://be-datahive.com/), [API](https://be-datahive.com/documentation.html), or [Python Library](https://pypi.org/project/be-datahive/)

## Code Structure
    run_processing.py             - runs all data processing functions
    initial_data_processing.py    - contains all functions for the initial data processing of study data
    data_enrichment.py            - contains all functions used to enrich base editing data
    encodings.py                  - contains all functions used to encode base editing data
## Included Studies
| Title                                                                                                                                 | Authors          | Journal                | Year |
|---------------------------------------------------------------------------------------------------------------------------------------|------------------|------------------------|------|
| [Determinants of Base Editing Outcomes from Target Library Analysis and Machine Learning](https://www.sciencedirect.com/science/article/pii/S0092867420306322)                                             | Arbab et al.     | Cell                   | 2020 |
| [Optimization of C-to-G base editors with sequence context preference predictable by machine learning methods](https://www.nature.com/articles/s41467-021-25217-y)                        | Yuan et al.      | Nature Communications  | 2021 |
| [Predicting base editing outcomes using position-specific sequence determinants](https://academic.oup.com/nar/article/50/6/3551/6548303?login=false)                                                     | Pallaseni et al. | Nucleic Acids Research | 2021 |
| [Predicting base editing outcomes with an attention-based deep learning algorithm trained on high-throughput target library screens](https://www.nature.com/articles/s41467-021-25375-z) | Marquart et al.  | Nature Communications  | 2021 |
| [Sequence-specific prediction of the efficiencies of adenine and cytosine base editors](https://www.nature.com/articles/s41587-020-0573-5)                                               | Song et al.      | Nature Biotechnology   | 2020 |

## Changelog
- **v2.0 (2026):** Minor updates to the calculation of per-position editing fractions and 0-based protospacer position alignment (`Position_0` marking the first protospacer base) for the Arbab et al. and Pallaseni et al. studies. Reference-base outcome fractions for Pallaseni et al. were also recomputed on the fractional scale (clamped at 0) to resolve negative values from the earlier percentage representation. Database v2.0 is now active. Database v1.0 is available upon request from the authors.
- **v1.0 (2024):** Initial release accompanying Schneider & Minary, *BMC Bioinformatics* 25, 330 (2024) ([https://doi.org/10.1186/s12859-024-05898-0](https://doi.org/10.1186/s12859-024-05898-0)).
