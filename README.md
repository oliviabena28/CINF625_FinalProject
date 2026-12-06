**Project Introduction & Scope (from Final Paper)**

Wildlife tracking studies seek to answer complex behavioral questions about how animals move and make decisions under uncertainty [1]. Modeling animal movement is challenging—given the complexity of behavior, decisions often depend on many variables beyond movement alone [2]. Simulating or combining these behaviors using computer modeling is a complex problem that many advanced movement ecologists are still working to understand [2], [3], [4], [5]. As a novice researcher entering this field, my job is to catch up to those who have worked on these problems for decades and keep pace with this rapidly evolving technology.

Movement ecologists study bird migration to analyze their life-history patterns in response to environmental or habitat-based changes [1]. Historically, researchers have studied bird migration using catch-and-release programs, bio-logging, accelerometers, radars, and other technologies [6]. While reliable for many animal studies, complex computer models need ample ground-truth records to accurately simulate and predict migratory behavior. More recently, global positioning system (GPS) trackers have addressed this problem by tracking birds via satellites, taking GPS fixes at high rates, and providing enough data (coordinates, timestamps, among other variables) to begin the sense-making process for modeling migration [7].  

As an information science student, my opportunity to engage in this domain is limited by the publicly available datasets: they must be technologically recent, rich in GPS tracking, and include a wide range of individuals to begin forming an understanding of a species’ behavior for modeling. Data repositories such as Movebank provide open-source datasets for a variety of species. Given my interest in studying behavioral patterns at the intersection of remote sensing and machine learning—and my interest in birding as a hobby—I narrowed my dataset choices to different bird species, including those where I can investigate behavioral modeling with GPS telemetry.

White storks (Ciconia ciconia) are an excellent example for a behavioral study—these birds are individualistic, meaning they rarely flock with other birds for migration [7]. These birds learn the majority of their migratory route through social cues at an early age, then make the migratory trek alone in adulthood. This learned behavior is ideal for studying movement, given the lack of influence from a population or flock-based movement during migration. Moreover, storks return to breeding and wintering sites with impressive fidelity year after year, indicating that they continue to follow this learned behavior once it is proven successful (in terms of survivability) [6].

One of the biggest limitations of a recent study I conducted was combining limited white stork GPS telemetry with limited remote sensing imagery, which produced noisy results [8]. This was mainly due to a lack of records to answer my complex question: Can we model wintering site fidelity in white storks by including habitat imagery for learned habitat features? The short records, for this model, were due to the fact that I was using the publicly available dataset by Fiedler et al. (2019) and reducing the 92 individual storks to around 30 individuals with short tracks and limited habitat imagery, which my sequential models struggled with, since they are used to ingesting larger amounts of data for learning [9]. Not to mention the risk of data leakage from mishandling individuals between training and testing sets. This realization led me to pivot my research question—especially since remote sensing imagery was not as helpful as I had hypothesized, and it added unnecessary complexity. In fact, I needed to take an even bigger step back: before I begin to answer more complex questions, I need to start at the beginning and build up to introducing complex variables. This project meets this criterion by teaching me to start simple and become more familiar with the data-mining side of this problem before I dive into modeling the more complex behavioral and ecological questions for my research.

The two main contributions of this work are (1) a fused tabular dataset from seven studies, with a total of 326 white stork individuals and over two million GPS fixes for analysis, and (2) benchmarks for 14 machine learning classifiers on their ability to predict three heuristic behavioral states for white storks. The former addresses the data-poor limitation I faced in my previous studies. Each LifeTrack stork dataset was collected for different ecological research questions and therefore was not tailored to my own, which requires ample records of migratory behavior to compare with other types of stork movement. By fusing the studies, I address this gap by acquiring enough data to achieve these goals. The second contribution requires creating labels for behavioral states based on these records, which are treated as hidden states. In the literature, these states are often modeled as chains of states to determine behavior [2]. This modeling (using hidden Markov models) is complex on its own and sits outside the scope of this data mining course project. I plan to incorporate this in future studies to make my research more rigorous, but to keep my goals simple and focused on learning how to mine data (clean and pre-process, and analyze through machine learning), I heuristically label these behavioral states. This means I label them by segmenting based on movement speed. Then, I implement 7 traditional ML and 4 deep learning algorithms, as well as 3 newer methods, to benchmark initial results on this fused dataset. The results of this project are compared using a standard classification report (accuracy, precision, recall, F1 measure, Cohen’s Kappa, and Receiver Operating Characteristic Area under the Curve (ROC AUC)) to ensure the data was not over- or underfitted and that the true positive labels were predicted correctly across classes. 

**How to Run Python Code**

This repository is handled by a uv virtual environment. Before running any code, run in terminal:
  - uv sync
  - uv run python [module].py


predicting_movement/forecasting.py is my main module for running the models and their evaluation metrics. 

**Datasets**

- W. Fiedler et al., “Data from: Study ‘LifeTrack White Stork SW Germany’ (2013-2023),” Jan. 2024, Accessed: Oct. 08, 2026. [Online]. Available: https://datarepository.movebank.org/handle/10255/move.1685
- W. Fiedler, E. Leppelsack, H. Leppelsack, T. Stahl, O. Wieding, and M. Wikelski, “Data from: Study ‘LifeTrack White Stork Bavaria’ (2014-2023),” Jan. 2024, Accessed: Oct. 08, 2026. [Online]. Available: https://datarepository.movebank.org/handle/10255/move.1686
- W. Fiedler, W. Niederer, A. Schönenberger, A. Flack, and M. Wikelski, “Data from: Study ‘LifeTrack White Stork Vorarlberg’ (2016-2023),” Jan. 2024, Accessed: Oct. 08, 2026. [Online]. Available: https://datarepository.movebank.org/handle/10255/move.1684
- W. Fiedler et al., “Data from: Study ‘LifeTrack White Stork Rheinland-Pfalz’ (2015-2023),” Jan. 2024, Accessed: Oct. 08, 2026. [Online]. Available: https://datarepository.movebank.org/handle/10255/move.1687
- Q. Maxhuni, A. Gashi, L. Hoxha, G. Wolf, and W. Fiedler, “LifeTrack White Stork Kosova-gps.” Movebank Data Repository, 2021. doi: 10.5441/001/1.S367RD3K/1. https://datarepository.movebank.org/entities/datapackage/09b3694c-5ea1-485f-a1d8-f4e11699ef74
- W. Fiedler, A. Flack, A. Schmid, U. Reinhard, and M. Wikelski, “Data from: Study ‘LifeTrack White Stork Oberschwaben’ (2014-2023).” Movebank Data Repository, Jan. 16, 2024. doi: 10.5441/001/1.C42J3JS7_2. https://datarepository.movebank.org/entities/datapackage/86008da5-779d-4d96-ac83-66652b552402
- R. Grasso et al., “Data from: Study ‘LifeTrack White Stork Sicily.’” Movebank Data Repository, 2021. doi: 10.5441/001/1.4V8Q16QF. https://datarepository.movebank.org/entities/datapackage/48289b21-92d7-4d54-85b2-bce60b331953





**References**

[1] R. Nathan et al., “A movement ecology paradigm for unifying organismal movement research,” Proc. Natl. Acad. Sci., vol. 105, no. 49, pp. 19052–19059, Dec. 2008, doi: 10.1073/pnas.0800375105.

[2]	E. Pirotta, T. Katzner, T. A. Miller, A. E. Duerr, M. A. Braham, and L. New, “State-space modelling of the flight behaviour of a soaring bird provides new insights to migratory strategies,” Funct. Ecol., vol. 32, no. 9, pp. 2205–2215, 2018, doi: 10.1111/1365-2435.13180.

[3]	H. Yu and M. Klaassen, “R package for animal behavior classification from accelerometer data—rabc,” Ecol. Evol., vol. 11, no. 18, pp. 12364–12377, 2021, doi: 10.1002/ece3.7937.

[4]	H. Yu et al., “An evaluation of machine learning classifiers for next-generation, continuous-ethogram smart trackers,” Mov. Ecol., vol. 9, no. 1, p. 15, Mar. 2021, doi: 10.1186/s40462-021-00245-x.

[5]	L. Wang, R. Arablouei, F. A. P. Alvarenga, and G. J. Bishop-Hurley, “Animal Behavior Classification via Accelerometry Data and Recurrent Neural Networks,” 2021, arXiv. doi: 10.48550/ARXIV.2111.12843.

[6]	P. Kerlinger, How birds migrate, 1st ed. Stackpole Books, 1995.

[7]	A. Flack et al., “Costs of migratory decisions: A comparison across eight white stork populations,” Sci. Adv., vol. 2, no. 1, p. e1500931, Jan. 2016, doi: 10.1126/sciadv.1500931.

[8]	O. R. Ben Aoumeur and K. A. Cornell, “A stork’s eye view: multimodal fusion of GPS telemetry and satellite imagery for migratory wintering site fidelity prediction,” in Remote Sensing for Agriculture, Ecosystems, and Hydrology XXVIII, C. M. Neale and A. Maltese, Eds., Edinburgh, United Kingdom: SPIE, Nov. 2026, p. 9. doi: 10.1117/12.3116930.

[9]	W. Fiedler et al., “Data from: Study ‘LifeTrack White Stork SW Germany’ (2013-2023),” Jan. 2024, Accessed: Oct. 08, 2026. [Online]. Available: https://datarepository.movebank.org/handle/10255/move.1685
