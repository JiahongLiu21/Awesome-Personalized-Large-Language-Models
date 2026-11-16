# Awesome Personalized Large Language Models (PLLMs)
[![](https://img.shields.io/badge/📑-Survey_Paper-blue)](https://arxiv.org/abs/2502.11528)
[![Awesome](https://awesome.re/badge.svg)](https://github.com/JiahongLiu21/Awesome-Personalized-Large-Language-Models)
![](https://img.shields.io/github/last-commit/JiahongLiu21/Awesome-Personalized-Large-Language-Models) 
![](https://img.shields.io/badge/PRs-Welcome-red)
<img src="https://badges.pufler.dev/visits/jiahongliu21/Awesome-Personalized-Large-Language-Models?style=flat-square&logo=github">
![](https://img.shields.io/github/stars/JiahongLiu21/Awesome-Personalized-Large-Language-Models?color=yellow)
![](https://img.shields.io/github/forks/JiahongLiu21/Awesome-Personalized-Large-Language-Models?color=lightblue)

This repository focuses on personalized large language models (LLMs) that leverage user data to generate tailored responses based on individual user preferences. Our survey paper can be accessed on arXiv and we welcome any discussion and feedback! 

* **A Survey of Personalized Large Language Models: Progress and Future Directions** [https://arxiv.org/abs/2502.11528]

<table style="width: 100%;">
  <tr>
    <td style="width: 60%;">
      <ul>
        <li><a href="#personalized-prompting">Personalized Prompting</a></li>
        <ul>
          <li><a href="#profile-augmented-prompting-pag">Profile-Augmented</a></li>
          <li><a href="#retrieval-augmented-prompting-rag">Retrieval-Augmented</a></li>
          <li><a href="#soft-fused-prompting">Soft-Fused</a></li>
          <li><a href="#contrastive-prompting">Contrastive</a></li>
        </ul>
        <li><a href="#personalized-adaptation">Personalized Adaptation</a></li>
        <ul>
          <li><a href="#one-peft-all-users-one4all">One4All</a></li>
          <li><a href="#one-peft-per-users-one4one">One4One</a></li>
        </ul>
        <li><a href="#personalized-alignment">Personalized Alignment</a></li>
        <ul>
          <li><a href="#data-construction">Data</a></li>
          <li><a href="#optimization">Optimization</a></li>
        </ul>
        <li><a href="#system-agent">System (Agent)</a></li>
        <ul>
          <li><a href="#model-selection--routing">Model Selection / Routing</a></li>
        </ul>
        <li><a href="#trustworthiness">Trustworthiness</a></li>
        <ul>
          <li><a href="#safety">Safety</a></li>
          <li><a href="#watermarking">Watermarking</a></li>
        </ul>
        <li><a href="#analysis">Analysis</a></li>
        <li><a href="#benchmark">Benchmark</a></li>
        <li><a href="#applications">Applications</a></li>
      </ul>
    </td>
    <td>
      <img src="Figures/framework.png" alt="Awesome Personalized LLMs" width="700">
    </td>
  </tr>
</table>

---

## Personalized Prompting

### Profile-Augmented Prompting (PAG)

|  Method   |                                             Paper Title                                              |   Published At    |                                                                                                                                  Link                                                                                                                                  |
| :-------: | :--------------------------------------------------------------------------------------------------: | :---------------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| *Cue-CoT* |      Cue-cot:Chain-of-thought prompting for responding to in-depth dialogue questions with llms      | EMNLP'23 Findings |                        [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2305.11792) [![Github](https://img.shields.io/github/stars/ruleGreen/Cue-CoT.svg?style=social&label=Github)](https://github.com/ruleGreen/Cue-CoT)                        |
|  *PAG*  |  Integrating Summarization and Retrieval for Enhanced Personalization via Large Language Models |      CIKM'23       |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2310.20081)               |
|  *ONCE*  | ONCE: Boosting Content-based Recommendation with Both Open- and Closed-source Large Language Models |      WSDM'24       |                     [![Paper](https://img.shields.io/badge/Paper-blue)]([https://arxiv.org/abs/2306.07206](https://arxiv.org/abs/2305.06566)) [![Github](https://img.shields.io/github/stars/Jyonn/ONCE.svg?style=social&label=Github)](https://github.com/Jyonn/ONCE) |
|  *Matryoshka* | Matryoshka Pilot: Learning to Drive Black-Box LLMs with LLMs |     NeurIPS'25       | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2410.20749) [![Github](https://img.shields.io/github/stars/lichangh20/Matryoshka.svg?style=social&label=Github)](https://github.com/lichangh20/Matryoshka) |
|  *RewriterSlRl* | Learning to Rewrite Prompts for Personalized Text Generation |    WWW '24   | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2310.00152)  |
|  _DPL_ | Measuring What Makes You Unique: Difference-Aware User Modeling for Enhancing LLM Personalization |   ACL'25 Findings         |  [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2503.02450) [![Github](https://img.shields.io/github/stars/SnowCharmQ/DPL.svg?style=social&label=Github)](https://github.com/SnowCharmQ/DPL) |
| *R2P* |      Reasoning Meets Personalization: Unleashing the Potential of Large Reasoning Model for Personalized Generation      | Arxiv'25 |                        [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2505.17571)             |
| *EXP3RT* |      Review-driven Personalized Preference Reasoning with Large Language Models for Recommendation      | SIGIR'25 |                        [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2408.06276)        [![Github](https://img.shields.io/github/stars/MatthewKKai/MaLP.svg?style=social&label=Github)](https://github.com/jieyong99/EXP3RT)     |
| *Attn-GS* | Attn-GS: Attention-Guided Context Compression for Efficient Personalized LLMs | ACL'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.acl-long.1663/) |
| *ExPerT (Expertise)* | ExPerT: Personalizing LLM Responses to Users' Domain Expertise via Query-Wise Semantic and Keystroke Behavioral Cues | ACL'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.acl-long.959/) |
| *PerDucer* | PerDucer: Keyphrase-Driven Personalization Inducer for Summarization from User Histories | ACL'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.findings-acl.1035/) |
| *AlignXada* | Learning Preference Adaptation for Large Language Model Personalization via Verbal Reinforcement Learning | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2608.09507) |
| *CORE* | Toward Robust Personalized Alignment for LLMs: Mitigating Persona Drift in Multi-Turn Dialogue | EMNLP'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2609.12373) |
| *HyperTrace* | HyperTrace: Hypothesis-Based Preference Tracing for Online LLM Personalization | EMNLP'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2609.09835) [![Github](https://img.shields.io/github/stars/jiseshen/HyperTrace.svg?style=social&label=Github)](https://github.com/jiseshen/HyperTrace) |
| *PersonaFactor* | PersonaFactor: Preference Factors with Dynamic Selection for LLM Personalization | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.16372) |


### Retrieval-Augmented Prompting (RAG)

|  Method   |                                             Paper Title                                              |   Published At    |                                                                                                                                  Link                                                                                                                                  |
| :-------: | :--------------------------------------------------------------------------------------------------: | :---------------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
|  _MemPrompt_ | Memory-assisted prompt editing to improve GPT-3 after deployment |     EMNLP'22       | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2201.06009) [![Github](https://img.shields.io/github/stars/madaan/memprompt.svg?style=social&label=Github)](https://github.com/madaan/memprompt) |
| _TeachMe_  | Towards Teachable Reasoning Systems: Using a Dynamic Memory of User Feedback for Continual System Improvement |    EMNLP'22        | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2204.13074) |
| _MSP_  | Less is More: Learning to Refine Dialogue History for Personalized Dialogue Generation |    ACL'22        |   [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2204.08128) [![Github](https://img.shields.io/github/stars/bangbangbang12315/MSP.svg?style=social&label=Github)](https://github.com/bangbangbang12315/MSP/tree/release) |
|  *RECAP*  | RECAP: Retrieval-Enhanced Context-Aware Prefix Encoder for Personalized Dialogue Response Generation |      ACL'23       |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2306.07206) [![Github](https://img.shields.io/github/stars/isi-nlp/RECAP.svg?style=social&label=Github)](https://github.com/isi-nlp/RECAP/tree/main)                     |
|   | Long-Term Memory for Large Language Models Through Topic-Based Vector Database |     IALP'23       |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://ieeexplore.ieee.org/document/10337079) |
|  _AuthorPred_ | Teach LLMs to Personalize -- An Approach inspired by Writing Education  |     LLM-IGS @ WSDM'24      |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2308.07968) |
|  _MaLP_ | LLM-based Medical Assistant Personalization with Short- and Long-Term Memory Coordination |   NAACL'24         |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2309.11696) [![Github](https://img.shields.io/github/stars/MatthewKKai/MaLP.svg?style=social&label=Github)](https://github.com/MatthewKKai/MaLP) |
|  _MemoRAG_ | MemoRAG: Moving towards Next-Gen RAG Via Memory-Inspired Knowledge Discovery |   WebConf'25         |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2409.05591) [![Github](https://img.shields.io/github/stars/qhjqhj00/MemoRAG.svg?style=social&label=Github)](https://github.com/qhjqhj00/MemoRAG) |
|  _PEARL_ | Pearl: Personalizing Large Language Model Writing Assistants with Generation-Calibrated Retrievers |    CustomNLP4U@  EMNLP'24        |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2311.09180) |
|  _CoPS_ | Cognitive Personalized Search Integrating Large Language Models with an Efficient Memory Mechanism |    WebConf'24        |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2402.10548) |
| _LaMP_  | LaMP: When Large Language Models Meet Personalization |    ACL'24        | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2304.11406) [![Github](https://img.shields.io/github/stars/LaMP-Benchmark/LaMP.svg?style=social&label=Github)](https://github.com/LaMP-Benchmark/LaMP) |
|  *ROPG / RSPG*| Optimization Methods for Personalizing Large Language Models through Retrieval Augmentation |  SIGIR'24          |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2404.05970) [![Github](https://img.shields.io/github/stars/LaMP-Benchmark/LaMP.svg?style=social&label=Github)](https://github.com/LaMP-Benchmark/LaMP) |
|  _HYDRA_ | HYDRA: Model Factorization Framework for Black-Box LLM Personalization | NeurIPS'24           |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2406.02888) [![Github](https://img.shields.io/github/stars/night-chen/HYDRA.svg?style=social&label=Github)](https://github.com/night-chen/HYDRA) |
| *TACITREE*| Toward Multi-Session Personalized Conversation: A Large-Scale Dataset and Hierarchical Tree Framework for Implicit Reasoning | EMNLP'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2503.07018) [![Github](https://img.shields.io/github/stars/Kaylee0501/ImplexConv.svg?style=social&label=Github)](https://github.com/Kaylee0501/ImplexConv)|
|  _Persona-DB_ | Persona-DB: Efficient Large Language Model Personalization for Response Prediction with Collaborative Data Refinement | COLING'25           |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2402.11060) [![Github](https://img.shields.io/github/stars/chenkaisun/Persona-DB.svg?style=social&label=Github)](https://github.com/chenkaisun/Persona-DB) |
|  _CFRAG_ | Retrieval Augmented Generation with Collaborative Filtering for Personalized Text Generation | SIGIR'25           |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2504.05731) [![Github](https://img.shields.io/github/stars/TengShi-RUC/CFRAG.svg?style=social&label=Github)](https://github.com/TengShi-RUC/CFRAG) |
| _AP-Bots_  | Improving RAG for Personalization with Author Features and Contrastive Examples | ECIR'25           |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2504.08745) [![Github](https://img.shields.io/github/stars/myazann/AP-Bots.svg?style=social&label=Github)](https://github.com/myazann/AP-Bots) |
| _FERMI_  | Few-shot Personalization of LLMs with Mis-aligned Responses | NAACL'25           |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2025.naacl-long.598/) [![Github](https://img.shields.io/github/stars/bbuing9/Fermi.svg?style=social&label=Github)](https://github.com/bbuing9/Fermi) |
| _RPM_  | RPM: Reasoning-Level Personalization for Black-Box Large Language Models | ICLR'26           | [![Paper](https://img.shields.io/badge/Paper-blue)](https://iclr.cc/virtual/2026/poster/10007420) [![Github](https://img.shields.io/github/stars/jieyong99/RPM.svg?style=social&label=Github)](https://github.com/jieyong99/RPM) |
| _PRIME_  | PRIME: Large Language Model Personalization with Cognitive Dual-Memory and Personalized Thought Process | EMNLP'25           |         [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2507.04607) |
| *MemWeaver* | MemWeaver: A Hierarchical Memory from Textual Interactive Behaviors for Personalized Generation | WWW'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2510.07713) [![Github](https://img.shields.io/github/stars/fishsure/MemWeaver.svg?style=social&label=Github)](https://github.com/fishsure/MemWeaver) |
| *PURPLE* | Optimizing User Profiles via Contextual Bandits for Retrieval-Augmented LLM Personalization | ACL'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.acl-long.1467/) |
| *PBR* | Personalize Before Retrieve: LLM-based Personalized Query Expansion for User-Centric Retrieval | AAAI'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://ojs.aaai.org/index.php/AAAI/article/view/38679) [![Github](https://img.shields.io/github/stars/Zhang-Yingyi/PBR-code.svg?style=social&label=Github)](https://github.com/Zhang-Yingyi/PBR-code) |
| *PR2* | Learning to Reason for Multi-Step Retrieval of Personal Context in Personalized Question Answering | SIGIR'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2602.19317) |



### Soft-Fused Prompting

|  Method   |                                             Paper Title                                              |   Published At    |                                                                                                                                  Link                                                                                                                                  |
| :-------: | :--------------------------------------------------------------------------------------------------: | :---------------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| *GSMN*  | Personalized Response Generation via Generative Split Memory Network |     NAACL'21       |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2021.naacl-main.157/) |
|  *RECAP*  | RECAP: Retrieval-Enhanced Context-Aware Prefix Encoder for Personalized Dialogue Response Generation |      ACL'23       |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2306.07206) [![Github](https://img.shields.io/github/stars/isi-nlp/RECAP.svg?style=social&label=Github)](https://github.com/isi-nlp/RECAP/tree/main)                     |
| _UEM_  | User Embedding Model for Personalized Language Prompting |     PERSONALIZE@   ACL'24       |  [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2401.04858) |
| _PERSOMA_  | PERSOMA: PERsonalized SOft ProMpt Adapter Architecture for Personalized Language Prompting |  GenAIRecP@  KDD'24          |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2408.00960)|
| *REGEN*  | Beyond Retrieval: Generating Narratives in Conversational Recommender Systems |    WWW'25 Companion        | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2410.16780) |
| *PeaPOD*  | Collaborative User Prompt for Personalized Generative Recommendation |    PALS @ EMNLP'25        |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2407.05033) [![Github](https://img.shields.io/github/stars/jeromeramos70/peapod.svg?style=social&label=Github)](https://github.com/jeromeramos70/peapod) |
|  *User-LLM* | User-LLM: Efficient LLM Contextualization with User Embeddings |    WWW'25 Companion        |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2402.13598) |
| *ComMer*  | ComMer: a Framework for Compressing and Merging User Data for Personalization  |     Arxiv'25       |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2501.03276) |
| *PPlug*  | LLMs + Persona-Plug = Personalized LLMs |     ACL'25       |  [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2409.11901) [![Github](https://img.shields.io/github/stars/rucliujn/PPlug.svg?style=social&label=Github)](https://github.com/rucliujn/PPlug) |
| *DEP*  | Latent Inter-User Difference Modeling for LLM Personalization |     EMNLP'25       |  [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2507.20849) [![Github](https://img.shields.io/github/stars/SnowCharmQ/DEP.svg?style=social&label=Github)](https://github.com/SnowCharmQ/DEP) |
|  *CBP-Tuning* | CBP-Tuning: Efficient Local Customization for Black-box Large Language Models  |        EMNLP'25    |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2509.12112) |
| *UniCTokens*  | UniCTokens: Boosting Personalized Understanding and Generation via Unified Concept Tokens | NeurIPS'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://neurips.cc/virtual/2025/loc/san-diego/poster/116748) |
| *TAP-PER* | Beyond Retrieval: Learning Compact User Representations for Scalable LLM Personalization | EMNLP'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2606.04547) [![Github](https://img.shields.io/github/stars/heng380/TAP-PER.svg?style=social&label=Github)](https://github.com/heng380/TAP-PER) |
| *FlyThinker* | Think-While-Generating: On-the-Fly Reasoning for Personalized Long-Form Generation | ICLR'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2512.06690) |
| *PUMA (Prompt Migration)* | Don't Start Over: A Cost-Effective Framework for Migrating Personalized Prompts Between LLMs | AAAI'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://ojs.aaai.org/index.php/AAAI/article/view/40805) [![Github](https://img.shields.io/github/stars/Kimagure7/Dont-Start-Over.svg?style=social&label=Github)](https://github.com/Kimagure7/Dont-Start-Over) |
| *CoPersona* | CoPersona: Collaborative Persona Graphs for Robust LLM Personalization | KDD'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2607.01485) |
| *REPAIR (Preference State)* | Not All Is Lost: Repairing Lossy User Preference States of Personalization Encoders | NeurIPS'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.01270) |
| *PsPLUG* | Do Implicit Personalization and Explicit Styles Conflict? PsPLUG: A Lightweight Plug-in for Balancing Personalization and Style in Customized LLMs | EMNLP'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.emnlp-main.43/) |


### Contrastive Prompting

|  Method   |                                             Paper Title                                              |   Published At    |                                                                                                                                  Link                                                                                                                                  |
| :-------: | :--------------------------------------------------------------------------------------------------: | :---------------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
|  _CoS_ | (CoS: Enhancing Personalization and Mitigating Bias with Context Steering) <br> Context Steering: Controllable Personalization at Inference Time |   ICLR'25         |  [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2405.01768) [![Paper](https://img.shields.io/badge/Paper-blue)](https://openreview.net/forum?id=xQCXInDq0m) [![Github](https://img.shields.io/github/stars/sashrikap/context-steering.svg?style=social&label=Github)](https://github.com/sashrikap/context-steering) |
| *StyleVector* | Personalized Text Generation with Contrastive Activation Steering | ACL'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2503.05213) |
| *CoSteer* | CoSteer: Collaborative Decoding-Time Personalization via Local Delta Steering | Arxiv'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2507.04756) |
| *Fints* | Fints: Efficient Inference-Time Personalization for LLMs with Fine-Grained Instance-Tailored Steering | Arxiv'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2510.27206) [![Github](https://img.shields.io/github/stars/KounianhuaDu/Fints.svg?style=social&label=Github)](https://github.com/KounianhuaDu/Fints) |
| *SteerX* | SteerX: Disentangled Steering for LLM Personalization | Arxiv'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2510.22256) |
| *UPSHIFT* | UPSHIFT: User Preference Steering from Human-AI Interaction Feedback Traces | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2611.02667) |


## Personalized Adaptation

### One PEFT All Users (One4All)

|  Method   |                                             Paper Title                                              |   Published At    |                                                                                                                                  Link                                                                                                                                  |
| :-------: | :--------------------------------------------------------------------------------------------------: | :---------------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
|  UserIdentifier | UserIdentifier: Implicit User Representations for Simple and Effective Personalized Sentiment Analysis |   FL4NLP @  ACL'22         |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2110.00135) |
|  *PEFT-U* |       PEFT-U: Parameter-Efficient Fine-Tuning for User Personalization      |        Arxiv'24           |  [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2407.18078) [![Github](https://img.shields.io/github/stars/ChrisIsKing/Parameter-Efficient-Personalization.svg?style=social&label=Github)](https://github.com/ChrisIsKing/Parameter-Efficient-Personalization) |
|  *PLoRA* | Personalized LoRA for Human-Centered Text Understanding |     AAAI'24          |                  [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2403.06208) [![Github](https://img.shields.io/github/stars/yoyo-yun/PLoRA.svg?style=social&label=Github)](https://github.com/yoyo-yun/PLoRA) |
| *LM-P / CLS-P*  | Personalized Large Language Models |           SENTIRE@   ICDM'24 |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2402.09269) |
| *Review-LLM*  | Review-LLM: Harnessing Large Language Models for Personalized Review Generation |      Arxiv'24      |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2407.07487)  |
|  *MiLP* | Personalized LLM Response Generation with Parameterized Memory Injection |        Arxiv'24    |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2404.03565) [![Github](https://img.shields.io/github/stars/MatthewKKai/MiLP.svg?style=social&label=Github)](https://github.com/MatthewKKai/MiLP) |
| *IGD* | IGD: Token Decisiveness Modeling via Information Gain in LLMs for Personalized Recommendation | NeurIPS'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://neurips.cc/virtual/2025/loc/san-diego/poster/115119) [![Github](https://img.shields.io/github/stars/ZJLin2oo1/IGD.svg?style=social&label=Github)](https://github.com/ZJLin2oo1/IGD) |
| *LatentPersonal* | Unlocking Latent Personalization in LLMs | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2609.33182) |




### One PEFT Per Users (One4One)

|  Method   |                                             Paper Title                                              |   Published At    |                                                                                                                                  Link                                                                                                                                  |
| :-------: | :--------------------------------------------------------------------------------------------------: | :---------------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
|  *UserAdapter* | UserAdapter: Few-Shot User Learning in Sentiment Analysis |   ACL'21 Findings         |      [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2021.findings-acl.129.pdf) |
| *RecLoRA*  | Lifelong Personalized Low-Rank Adaptation of Large Language Models for Recommendation   |      Arxiv'24      | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2408.03533) |
| *iLoRA*  | Customizing Language Models with Instance-wise Lora for Sequential Recommendation |    NeurIPS'24        |  [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2408.10159) [![Github](https://img.shields.io/github/stars/AkaliKong/iLoRA.svg?style=social&label=Github)](https://github.com/AkaliKong/iLoRA) |
|  *PocketLLM* | PocketLLM: Enabling On-Device Fine-Tuning for Personalized LLMs |    PrivateNLP@   ACL'24        |  [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2407.01031) |
| *OPPU*  | Democratizing Large Language Models via Personalized Parameter-Efficient Fine-tuning |   EMNLP'24         | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2402.04401) [![Github](https://img.shields.io/github/stars/TamSiuhin/OPPU.svg?style=social&label=Github)]( https://github.com/TamSiuhin/OPPU) |
|  *Per-Pcs* | Personalized Pieces: Efficient Personalized Large Language Models through Collaborative Efforts |    EMNLP'24        | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2406.10471) [![Github](https://img.shields.io/github/stars/TamSiuhin/Per-Pcs.svg?style=social&label=Github)](https://github.com/TamSiuhin/Per-Pcs) |
|   | Personalized Collaborative Fine-Tuning for LLMs |  COLM'24           |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2404.09753) [![Github](https://img.shields.io/github/stars/epfml/personalized-collaborative-llms.svg?style=social&label=Github)](https://github.com/epfml/personalized-collaborative-llms) |
|  *FDLoRA* | FDLoRA: Personalized Federated Learning of Large Language Model via Dual LoRA Tuning | Arxiv'24   |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2406.07925) |
|  _HYDRA_ | HYDRA: Model Factorization Framework for Black-Box LLM Personalization | NeurIPS'24           |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2406.02888) [![Github](https://img.shields.io/github/stars/night-chen/HYDRA.svg?style=social&label=Github)](https://github.com/night-chen/HYDRA) |
|  *PROPER* | PROPER: A Progressive Learning Framework for Personalized Large Language Models with Group-Level Adaptation  |      ACL'25    |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2503.01303) [![Github](https://img.shields.io/github/stars/night-chen/HYDRA.svg?style=social&label=Github)](https://github.com/callanwu/PROPER) |
|  *HomeLLaMA* | Towards Privacy-Preserving and Personalized Smart Homes via Tailored Small Language Models  |        IEEE TMC'26    |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2507.08878) [![Github](https://img.shields.io/github/stars/night-chen/HYDRA.svg?style=social&label=Github)](https://github.com/unixyhuang/homellama) |
|  *MobiEdit* | MobiEdit: Resource-efficient Knowledge Editing for Personalized On-device LLMs  |        ICLR'26    | [![Paper](https://img.shields.io/badge/Paper-blue)](https://www.arxiv.org/abs/2506.13772) |
|    *CM*     | Unlearning Misalignment for Personalized LLM Adaptation via Instance-Response-Dependent Discrepancies | TMLR(09/2025), Journal Submissions | [![Paper](https://img.shields.io/badge/Paper-blue)](https://openreview.net/pdf?id=njE3swFBMc) |
| *Profile-to-PEFT* | Instant Personalized Large Language Model Adaptation via Hypernetwork | ACL'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2510.16282) [![Github](https://img.shields.io/github/stars/zhaoxuan/p2p.svg?style=social&label=Github)](https://zhaoxuan.info/p2p.github.io/) |
| *CoMiGS* | On-Device Collaborative Language Modeling via a Mixture of Generalists and Specialists | ICML'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2409.13931) [![Github](https://img.shields.io/github/stars/epfml/CoMiGS.svg?style=social&label=Github)](https://github.com/epfml/CoMiGS)|
| *PerFit* | PerFit: Exploring Personalization Shifts in Representation Space of LLMs | ICLR'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/7a1ac10ea9d98178a389c7fbb3575567-Abstract-Conference.html) [![Github](https://img.shields.io/github/stars/JiahongLiu21/PerFit.svg?style=social&label=Github)](https://github.com/JiahongLiu21/PerFit) |
| *LoGo* | From Personal to Collective: On the Role of Local and Global Knowledge in LLM Personalization | ACL'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.findings-acl.1478/) [![Github](https://img.shields.io/github/stars/Zehong-Wang/LoGo.svg?style=social&label=Github)](https://github.com/Zehong-Wang/LoGo) |
| *Meta-LoRA* | Learning to Adapt Cross-Domain Preferences via Meta-LoRA for LLM Personalization | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2608.12389) |
| *MTA* | MTA: A Merge-then-Adapt Framework for Personalized Large Language Models | ACL'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.acl-long.2040.pdf) [![Github](https://img.shields.io/github/stars/Applied-Machine-Learning-Lab/ACL2026_MTA.svg?style=social&label=Github)](https://github.com/Applied-Machine-Learning-Lab/ACL2026_MTA) |




## Personalized Alignment

### Data Construction
|    Method     |                         Paper Title                          |     Published At     |                             Link                             |
| :-----------: | :----------------------------------------------------------: | :------------------: | :----------------------------------------------------------: |
| *PLUM* | On the Way to LLM Personalization: Learning to Remember User Conversations | L2M2 @ ACL'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2411.13405) |
|      | Aligning to Thousands of Preferences via System Message Generalization | NeurIPS'24 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2405.17977) [![Github](https://img.shields.io/github/stars/allenai/FineGrainedRLHF.svg?style=social&label=Github)](https://github.com/kaistAI/Janus) |
|      | Enabling On-Device Large Language Model Personalization with Self-Supervised Data Selection and Synthesis | DAC'24 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2311.12275) |
| *PRISM* | The PRISM Alignment Dataset: What Participatory, Representative and Individualised Human Feedback Reveals About the Subjective and Multicultural Alignment of Large Language Models | NeurIPS'24 (Best Paper)| [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2404.16019) [![Github](https://img.shields.io/github/stars/HannahKirk/prism-alignment.svg?style=social&label=Github)](https://github.com/HannahKirk/prism-alignment) | 
| _PersonalLLM_ | PersonalLLM: Tailoring LLMs to Individual Preferences | ICLR'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2409.20296) [![Github](https://img.shields.io/github/stars/namkoong-lab/PersonalLLM.svg?style=social&label=Github)](https://github.com/namkoong-lab/PersonalLLM) |
|      | Aligning LLMs with Individual Preferences via Interaction | COLING'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2410.03642) [![Github](https://img.shields.io/github/stars/ShujinWu-0814/ALOE.svg?style=social&label=Github)](https://github.com/ShujinWu-0814/ALOE) |
| *AlignX* | From 1,000,000 Users to Every User: Scaling Up Personalized Preference for User-level Alignment | ACL'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.acl-long.1391/) |
| *PersonaGym / PersonaAtlas / PPOpt* | Synthetic Interaction Data for Scalable Personalization in Large Language Models | KDD'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2602.12394) [![Github](https://img.shields.io/github/stars/yccm/LLM-PPOpt.svg?style=social&label=Github)](https://github.com/yccm/LLM-PPOpt) |

### Optimization

|    Method     |                         Paper Title                          |     Published At     |                             Link                             |
| :-----------: | :----------------------------------------------------------: | :------------------: | :----------------------------------------------------------: |
| *MORLHF* | Fine-Grained Human Feedback Gives Better Rewards for Language Model Training | NeurIPS'23 |  [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2306.01693) [![Github](https://img.shields.io/github/stars/allenai/FineGrainedRLHF.svg?style=social&label=Github)](https://github.com/allenai/FineGrainedRLHF)    |
| *Personalized Soups* | Personalized Soups: Personalized Large Language Model Alignment via Post-hoc Parameter Merging | NeurIPS Workshop'23 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2310.11564) [![Github](https://img.shields.io/github/stars/joeljang/RLPHF.svg?style=social&label=Github)](https://github.com/joeljang/RLPHF) |
| *Reward Soups* | Rewarded soups: towards Pareto-optimal alignment by interpolating weights fine-tuned on diverse rewards | NuerIPS'23 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2306.04488) |
| *MODPO*  | Beyond One-Preference-Fits-All Alignment: Multi-Objective Direct Preference Optimization | ACL'24 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2310.03708) [![Github](https://img.shields.io/github/stars/ZHZisZZ/modpo.svg?style=social&label=Github)](https://github.com/ZHZisZZ/modpo) |
| *MOD* | Decoding-Time Language Model Alignment with Multiple Objectives | NeurIPS'24 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2406.18853) [![Github](https://img.shields.io/github/stars/srzer/MOD.svg?style=social&label=Github)](https://github.com/srzer/MOD) |
| *BiPO* | Personalized Steering of Large Language Models: Versatile Steering Vectors Through Bi-directional Preference Optimization | NeurIPS'24 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2406.00045) [![Github](https://img.shields.io/github/stars/CaoYuanpu/BiPO.svg?style=social&label=Github)](https://github.com/CaoYuanpu/BiPO) |
| *PPT* | Personalized Adaptation via In-Context Preference Learning | NeurIPS Workshop'24 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2410.14001) |
| *VPL* | Personalizing Reinforcement Learning from Human Feedback with Variational Preference Learning | NeurIPS'24 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2408.10075v1) [![Github](https://img.shields.io/github/stars/WEIRDLabUW/vpl_llm.svg?style=social&label=Github)](https://github.com/WEIRDLabUW/vpl_llm) |
| *CIPHER*, *PRELUDE* | Aligning LLM Agents by Learning Latent Preference from User Edits | NeurIPS'24 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2404.15269) [![Github](https://img.shields.io/github/stars/gao-g/prelude.svg?style=social&label=Github)](https://github.com/gao-g/prelude) |
| *CHAMELEON* | Personalize Your LLM: Fake it then Align it | NAACL'25 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2503.01048) |
| *REST-PG* | Reasoning-Enhanced Self-Training for Long-Form Personalized Text Generation | Arxiv'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2501.04167) |
| *Drift* | Drift: Decoding-time Personalized Alignments with Implicit User Preferences | EMNLP'25 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2502.14289)  [![Github](https://img.shields.io/github/stars/zowiezhang/Amulet.svg?style=social&label=Github)](https://github.com/minbeomkim/Drift) |
| *PAD* | PAD: Personalized Alignment of LLMs at Decoding-Time | ICLR'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2410.04070) [![Github](https://img.shields.io/github/stars/zjuruizhechen/PAD.svg?style=social&label=Github)](https://github.com/zjuruizhechen/PAD) |
| *Amulet* | Amulet: ReAlignment During Test Time for Personalized Preference Adaptation of LLMs | ICLR'25 | [![Home](https://img.shields.io/badge/Home-red)](https://zowiezhang.github.io/projects/Amulet/) [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2502.19148) [![Github](https://img.shields.io/github/stars/zowiezhang/Amulet.svg?style=social&label=Github)](https://github.com/zowiezhang/Amulet) |
| *RLPA* | Teaching Language Models to Evolve with Users: Dynamic Profile Modeling for Personalized Alignment | NeurIPS'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2505.15456) |
| *PROSE* | Aligning LLMs by Predicting Preferences from User Writing Samples | ICML'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2505.23815) |
| *DEEPER* | DEEPER Insight into Your User: Directed Persona Refinement for Dynamic Persona Modeling | ACL'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2025.acl-long.1177.pdf)[![Github](https://img.shields.io/github/stars/sheep333c/DEEPER.svg?style=social&label=Github)](https://github.com/sheep333c/DEEPER) |
| *PEvo* | Implicit Behavioral Alignment of Language Agents in High-Stakes Crowd Simulations | EMNLP'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2509.16457) |
| *NextQuill* | NextQuill: Causal Preference Modeling for Enhancing LLM Personalization | ICLR'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2506.02368) |
| *RePIC* | RePIC: Reinforced Post-Training for Personalizing Multi-Modal Language Models | NeurIPS'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://neurips.cc/virtual/2025/loc/san-diego/poster/119231) [![Github](https://img.shields.io/github/stars/oyt9306/RePIC.svg?style=social&label=Github)](https://github.com/oyt9306/RePIC) |
| *UserAlign* | Inference-Time Personalized Alignment with a Few User Preference Queries | NeurIPS'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://neurips.cc/virtual/2025/loc/san-diego/poster/116519) |
| *TagPR* | TagPR: Tag-Guided Process Supervision for Personalization Reasoning in Large Language Models | EMNLP'26 Main | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2509.23140) |
| *CURIO* | Enhancing Personalized Multi-Turn Dialogue with Curiosity Reward | NeurIPS'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://neurips.cc/virtual/2025/loc/san-diego/poster/115588) |
| *C-BPO* | Personalizing LLMs with Binary Feedback: A Preference-Calibrated Optimization Framework | ACL'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.acl-long.1222/) |
| *PerContrast / PerCE* | Rethinking Personalization in Large Language Models at the Token Level | ICML'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2603.06595) |
| *Critique-Post-Edit* | Towards Faithful and Controllable Personalization via Critique-Post-Edit Reinforcement Learning | EMNLP'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2510.18849) |
| *PALM* | Many Preferences, Few Policies: Compact Portfolios for Multi-Objective LLM Alignment | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2604.04144) |
| *GRASP* | Rubric-Aware On-Policy Self-Distillation for LLM Personalization | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2609.35262) [![Github](https://img.shields.io/github/stars/SnowCharmQ/GRASP.svg?style=social&label=Github)](https://github.com/SnowCharmQ/GRASP) |
| *MRM* | One Adapts to Any: Meta Reward Modeling for Personalized LLM Alignment | SIGIR'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2601.18731) [![Github](https://img.shields.io/github/stars/ModalityDance/MRM.svg?style=social&label=Github)](https://github.com/ModalityDance/MRM) |
| *P-GenRM* | P-GenRM: Personalized Generative Reward Model with Test-time User-based Scaling | ICLR'26 Oral | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2602.12116) |
| *T-POP* | T-POP: Test-Time Personalization with Online Preference Feedback | ICML'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2509.24696) |
| *PAFO* | PAFO: Pareto Fairness Optimization for Personalized Reward Modeling | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2606.07988) |
| *HypReflect* | Hypotheses-Guided Self Distillation for Continual Personalization | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2609.00251) |
| *APO* | Collaborative Personalized Preference Alignment for LLMs under Data Deficiency | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.05898) |
| *MIRROR* | MIRROR: From Imitation to Internalization in LLM Personalization | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.09795) |
| *Online Pairwise Personalization* | Online LLM Personalization from Pairwise Preferences Across Users | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.17203) |
| *Factorized Ranking* | Rethinking Personalized Generation: Test-Time Alignment via Factorized Ranking Models | NeurIPS'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2609.35695) [![Github](https://img.shields.io/github/stars/Martin-qyma/Rethinking-Personalized-Generation.svg?style=social&label=Github)](https://github.com/Martin-qyma/Rethinking-Personalized-Generation) |
| *TTP* | Test-Time Personalization: A Diagnostic Framework and Probabilistic Fix for Scaling Failures | NeurIPS'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2605.10991) |
| *P-Check* | P-Check: Advancing Personalized Reward Model via Learning to Generate Dynamic Checklist | ACL'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.acl-long.2011/) |
| *PLF* | Persona Learning from Feedback for Personalized AI Assistants | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.38561) |
| *CARD* | CARD: Cluster-level Adaptation with Reward-guided Decoding for Personalized Text Generation | EMNLP'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2601.06352) |
| *VRF* | Uncertainty-Aware Variational Reward Factorization via Probabilistic Preference Bases for LLM Personalization | COLM'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2604.00997) [![Github](https://img.shields.io/github/stars/Gyu-Seok-Lee/VRF_COLM26.svg?style=social&label=Github)](https://github.com/Gyu-Seok-Lee/VRF_COLM26) |
| *Jev-DLC* | Jev-DLC: Decision-Level Continual Learning from Typed Feedback | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.31521) |
| *PEARL (Preference Drift)* | PEARL: Prediction Error-Adaptive Regularized Learning for Selective Forgetting under Partial Preference Drift | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2611.05842) |
| *MATO* | MATO: Multi-objective Personalized Alignment with Test-time Optimization for Large Language Models | NeurIPS'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2605.25342) [![Github](https://img.shields.io/github/stars/RManLuo/MATO.svg?style=social&label=Github)](https://github.com/RManLuo/MATO) |
| *MoF* | MoF: Preference-Aware Mixture Modeling for Black-Box LLM Personalization | EMNLP'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.emnlp-main.533/) |
| *VAC* | Learning from Natural Language Feedback for Personalized Question Answering | SIGIR'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://doi.org/10.1145/3805712.3809747) |
| *FSPO* | FSPO: Few-Shot Optimization of Synthetic Preferences Personalizes to Real Users | ICLR'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://openreview.net/forum?id=SzEc5fSBXv) |


## System (Agent)





|  Method   |                                             Paper Title                                              |   Published At    |                                                                                                                                  Link                                                                                                                                  |
| :-------: | :--------------------------------------------------------------------------------------------------: | :---------------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| *LD_Agent* | Hello Again! LLM-powered Personalized Agent for Long-term Dialogue |   NAACL'25         |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2406.05925) [![Github](https://img.shields.io/github/stars/leolee99/LD-Agent.svg?style=social&label=Github)](https://github.com/leolee99/LD-Agent) |
| *PUMA*, *PersonalWAB Benchmark*| Large Language Models Empowered Personalized Web Agents | WWW'25 | [![Home](https://img.shields.io/badge/Home-red)](https://hongrucai.github.io/PersonalWAB/) [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2410.17236) [![Github](https://img.shields.io/github/stars/HongruCai/PersonalWAB.svg?style=social&label=Github)](https://github.com/HongruCai/PersonalWAB)|
| _PersonaAgent_  | PersonaAgent: Bridging Memory and Action for Personalized LLM Agents | ACL'26 Findings           |         [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2506.06254) |
| _Mem0_  | Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory | ECAI'25           |         [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2504.19413) [![Github](https://img.shields.io/github/stars/bbuing9/Fermi.svg?style=social&label=Github)](https://mem0.ai/research)|
| *EgoMem* | EgoMem: Lifelong Memory Agent for Full-duplex Omnimodal Models | Arxiv'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2509.11914) |
| *PersonaVLM* | PersonaVLM: Long-Term Personalized Multimodal LLMs | CVPR'26 Highlight | [![Home](https://img.shields.io/badge/Home-red)](https://personavlm.github.io/) [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2604.13074) [![Github](https://img.shields.io/github/stars/MiG-NJU/PersonaVLM.svg?style=social&label=Github)](https://github.com/MiG-NJU/PersonaVLM) |
| *PersonalAgent* | Towards Proactive Personalization through Profile Customization for Individual Users in Dialogues | ACL'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.findings-acl.159/) |
| *Me-Agent* | Me-Agent: A Personalized Mobile Agent with Two-Level User Habit Learning for Enhanced Interaction | ACL'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.findings-acl.1211/) |
| *PDR* | Personalized Deep Research: A User-Centric Framework, Dataset, and Hybrid Evaluation for Knowledge Discovery | SIGIR'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://doi.org/10.1145/3805712.3808609) [![Github](https://img.shields.io/github/stars/Applied-Machine-Learning-Lab/SIGIR2026_PDR.svg?style=social&label=Github)](https://github.com/Applied-Machine-Learning-Lab/SIGIR2026_PDR) |
| *Inside Out* | Inside Out: Evolving User-Centric Core Memory Trees for Long-Term Personalized Dialogue Systems | ACL'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.acl-long.614/) |
| *PROPER Agents* | PROPER Agents: Proactivity Driven Personalized Agents for Advancing Knowledge Gap Navigation | ACL'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.findings-acl.2082/) [![Github](https://img.shields.io/github/stars/i-kiran/ProPer-Agent.svg?style=social&label=Github)](https://github.com/i-kiran/ProPer-Agent) |
| *Pep* | Cold-Start Personalization via Training-Free Priors from Structured World Models | ICML'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2602.15012) |
| *PAHF* | Learning Personalized Agents from Human Feedback | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2602.16173) [![Github](https://img.shields.io/github/stars/facebookresearch/PAHF.svg?style=social&label=Github)](https://github.com/facebookresearch/PAHF) |
| *InTU* | Inferring the Unspoken: Aligning Embodied Agents with Implicit Preferences | EMNLP'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2502.00858) |
| *PAMO / MediateRec* | Personal-Agent Mediated Recommendation with Cross-Platform User History | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.07588) |
| *Personalization Matters* | Personalization Matters: Long-Horizon Conversation Agent with User-Centric Information in Online Shopping Interactions | AACL-IJCNLP'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.11375) [![Github](https://img.shields.io/github/stars/RenaGao/Multimodel_RAG_Indexing.svg?style=social&label=Github)](https://github.com/RenaGao/Multimodel_RAG_Indexing) |
| *MixUA*, *CrossLearnBench* | Who Remembers What? Multi-Granularity Memory Extraction for Multi-User, Multi-Agent Interaction | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2611.10439) |
| *EvoMemState* | EvoMemState: Evolving Memory State for Personal Agents | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2611.03743) [![Github](https://img.shields.io/github/stars/XMUDeepLIT/EvoMemState.svg?style=social&label=Github)](https://github.com/XMUDeepLIT/EvoMemState) |
| *Pulse* | Pulse: Long-Horizon Tasks Need Streaming Personalization | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2611.00988) |


### Model Selection / Routing

| Method | Paper Title | Published At | Link |
| :----: | :---------: | :----------: | :--: |
| *PEARL (Edge LLM Selection)* | PEARL: Profile-based Explainable Agent for Edge LLM Recommendation via Latent Decomposition | SIGIR'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://doi.org/10.1145/3805712.3809957) |


## Trustworthiness

### Safety

|  Keyword   | Paper Title | Published At | Link |
| :--------: | :---------: | :----------: | :--: |
| *Safety-Utility*  | Exploring Safety-Utility Trade-Offs in Personalized Language Models |  NAACL'25   | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2406.11107) |
| *PS-Bench* | When Personalization Legitimizes Risks: Uncovering Safety Vulnerabilities in Personalized Dialogue Agents | ACL'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.acl-long.1260/) |
| *FPPS* | When Personalization Misleads: Understanding and Mitigating Hallucinations in Personalized LLMs | ACL'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.findings-acl.395/) |
| *REPAIR (Privacy) / P3Bench* | Personalized Privacy Control in LLMs via Attention Head Intervention | EMNLP'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2608.21209) |
| *Disclosure Loop* | Disclosure Begets Disclosure: A Self-Reinforcing Privacy Loop in LLM Agents with Persistent Memory | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.28315) |
| *PRISM (Personalized Safety) / MPS-Bench* | When Seeing Overrides Knowing: Visual Dominance and Deferral-Based Method for Personalized Safety in VLMs | COLM'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2609.04281) |
| *PRISK* | Evaluating the Hidden Costs of Personalization in Large Language Models | EMNLP'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.emnlp-main.679/) |

### Watermarking

|  Method   | Paper Title | Published At | Link |
| :-------: | :---------: | :----------: | :--: |
| *SAEMark* | SAEMark: Shaping Signatures with Adaptable Encoder for Robust and Imperceptible Watermarking | NeurIPS'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://neurips.cc/virtual/2025/loc/san-diego/poster/115585) |



## Analysis

|  Keyword   |                                             Paper Title                                              |   Published At    |                                                                                                                                  Link                                                                                                                                  |
| :-------: | :--------------------------------------------------------------------------------------------------: | :---------------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| *Role of User Profile*  | Understanding the Role of User Profile in the Personalization of Large Language Models |  Arxiv'24           | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2406.17803) [![Github](https://img.shields.io/github/stars/Bingo-W/Personalisation-in-LLM.svg?style=social&label=Github)](https://github.com/Bingo-W/Personalisation-in-LLM) |
| *RAG vs. PEFT*  | Comparing Retrieval-Augmentation and Parameter-Efficient Fine-Tuning for Privacy-Preserving Personalization of Large Language Models |  ICTIR'25           | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2409.09510) |
| *PerCRS*  | Exploring the Impact of Personality Traits on Conversational Recommender Systems: A Simulation with Large Language Models |  Arxiv'25           | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2504.12313) |
| *Personalization Trap* | The Personalization Trap: How User Memory Alters Emotional Reasoning in LLMs | ACL'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.acl-short.43/) |
| *MyScholarQA* | Language Models Don't Know What You Want: Evaluating Personalization in Deep Research Needs Real Users | ACL'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.acl-long.723/) |
| *Human-Centered Evaluation* | Re-Centering Humans in LLM Personalization | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2606.06614) |
| *Personalized vs. Aggregated Preferences* | Position: Large Language Models Should Learn Personalized Rather Than Aggregated Human Preferences | ICML'26 Position | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2606.07629) |
| *Context-Sufficiency Frontier* | When More Data Is Not Enough: The Context-Sufficiency Frontier in Generative AI Personalization | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.00654) |
| *High-Stakes Personalization* | High-Stakes Personalization: Rethinking LLM Customization for Individual Investor Decision-Making | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2604.04300) |
| *MoE Personalization* | Explaining the Roles of Experts in Mixture-of-Experts LLMs for Personalization | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.22127) |
| *Longitudinal Personalization* | Tailored to you: longitudinal effects of personalising language models | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2609.20077) |
| *User-Governed Personalization* | LLM Agents Enable User-Governed Personalization Beyond Platform Boundaries | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2605.09794) |

## Metric

|                      Name                     |                     Paper Title                      | Published At |                                                                                                                                                         Link                                                                                                                                                         |
| :---------------------------------------------------: | :--------------------------------------------------: | :----------: | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| *EGISES* | Accuracy is Not Enough: Evaluating Personalization in Summarizers |  EMNLP'23 Findings  | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2407.00453) |
| *PerSEval* | PerSEval: Assessing Personalization in Text Summarizers |  TMLR'24   | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2407.00453) [![Github](https://img.shields.io/github/stars/KDM-LAB/Perseval-TMLR.svg?style=social&label=Github)](https://github.com/KDM-LAB/Perseval-TMLR) |
| *ExPerT* | ExPerT: Effective and Explainable Evaluation of Personalized Long-Form Text Generation |  ACL'25 Findings   | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2501.14956) [![Github](https://img.shields.io/github/stars/alirezasalemi7/ExPerT.svg?style=social&label=Github)](https://github.com/alirezasalemi7/ExPerT) |
| *PARL* | Preference-Aware Rubric Learning for Personalized Evaluation | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2605.31545) [![Github](https://img.shields.io/github/stars/SnowCharmQ/PARL.svg?style=social&label=Github)](https://github.com/SnowCharmQ/PARL) |
| *Personalized Benchmarking* | Personalized Benchmarking: Evaluating LLMs by Individual Preferences | ACL'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.findings-acl.31/) |
| *ConQual-Audit* | Neither Over- nor Under-Constrained: Evaluating LLM Personalization under a Constraint Qualification Audit | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.25676) |


## Benchmark
|                      Name                     |                     Paper Title                      | Published At |                                                                                                                                                         Link                                                                                                                                                         |
| :---------------------------------------------------: | :--------------------------------------------------: | :----------: | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| *PER-CHAT*  | Personalized Response Generation via Generative Split Memory Network |     NAACL'21       |                     [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2021.naacl-main.157/) [![Github](https://img.shields.io/github/stars/Willyoung2017/PER-CHAT.svg?style=social&label=Github)](https://github.com/Willyoung2017/PER-CHAT)|
| *LaMP* | LaMP: When Large Language Models Meet Personalization |  ACL'24   | [![Home](https://img.shields.io/badge/Home-red)](https://lamp-benchmark.github.io/) [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2304.11406) [![Github](https://img.shields.io/github/stars/LaMP-Benchmark/LaMP.svg?style=social&label=Github)](https://github.com/LaMP-Benchmark/LaMP) |
| *LongLaMP* | LongLaMP: A Benchmark for Personalized Long-form Text Generation |  Arxiv'24   | [![Home](https://img.shields.io/badge/Home-red)](https://longlamp-benchmark.github.io/) [![Paper](https://img.shields.io/badge/Paper-blue)](https://www.arxiv.org/abs/2407.11016) [![Github](https://img.shields.io/github/stars/LongLaMP-benchmark/LongLaMP-Benchmark.svg?style=social&label=Github)](https://github.com/LongLaMP-benchmark/LongLaMP-Benchmark) |
|  *PerLTQA* |       PerLTQA: A Personal Long-Term Memory Dataset for Memory Classification, Retrieval, and Fusion in Question Answering      |        SIGHAN@  ACL'24           |  [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2402.16288) [![Github](https://img.shields.io/github/stars/Elvin-Yiming-Du/PerLTQA.svg?style=social&label=Github)](https://github.com/Elvin-Yiming-Du/PerLTQA) |
|  *PEFT-U* |       PEFT-U: Parameter-Efficient Fine-Tuning for User Personalization      |        Arxiv'24           |  [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2407.18078) [![Github](https://img.shields.io/github/stars/ChrisIsKing/Parameter-Efficient-Personalization.svg?style=social&label=Github)](https://github.com/ChrisIsKing/Parameter-Efficient-Personalization) |
| *REGEN*  | Beyond Retrieval: Generating Narratives in Conversational Recommender Systems |    WWW'25 Companion        | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2410.16780) |
| *PRISM* |  The PRISM Alignment Dataset: What Participatory, Representative and Individualised Human Feedback Reveals About the Subjective and Multicultural Alignment of Large Language Models | NeurIPS'24 Best Paper Award | [![Hugging Face Dataset Hub](https://img.shields.io/badge/Hugging%20Face-Dataset%20Hub-%23D50032)](https://huggingface.co/datasets/HannahRoseKirk/prism-alignment) [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2404.16019) [![Github](https://img.shields.io/github/stars/HannahKirk/prism-alignment.svg?style=social&label=Github)](https://github.com/HannahKirk/prism-alignment)| 
|  *PersonalLLM* |       PersonalLLM: Tailoring LLMs to Individual Preferences      |       ICLR'25           | [![Hugging Face Dataset Hub](https://img.shields.io/badge/Hugging%20Face-Dataset%20Hub-%23D50032)](https://huggingface.co/datasets/namkoong-lab/PersonalLLM) [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2409.20296) [![Github](https://img.shields.io/github/stars/namkoong-lab/PersonalLLM.svg?style=social&label=Github)](https://github.com/namkoong-lab/PersonalLLM) |
| *ALOE* |  Aligning LLMs with Individual Preferences via Interaction | COLING'25 |  [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2410.03642) [![Github](https://img.shields.io/github/stars/ShujinWu-0814/ALOE.svg?style=social&label=Github)]( https://github.com/ShujinWu-0814/ALOE)| 
| *PGraphRAG* |  Personalized Graph-Based Retrieval for Large Language Models | PACLIC'25 |  [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2501.02157) [![Github](https://img.shields.io/github/stars/PGraphRAG-benchmark/PGraphRAG.svg?style=social&label=Github)](https://github.com/PGraphRAG-benchmark/PGraphRAG)|
| *PrefEval*|Do LLMs Recognize Your Preferences? Evaluating Personalized Preference Following in LLMs| ICLR'25 | [![Home](https://img.shields.io/badge/Home-red)](https://prefeval.github.io/) [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2502.09597) [![Github](https://img.shields.io/github/stars/amazon-science/PrefEval.svg?style=social&label=Github)](https://github.com/amazon-science/PrefEval)|
| *LongMemEval*| LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory | ICLR'25 | [![Home](https://img.shields.io/badge/Home-red)](https://xiaowu0162.github.io/long-mem-eval/) [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2410.10813) [![Github](https://img.shields.io/github/stars/xiaowu0162/LongMemEval.svg?style=social&label=Github)](https://github.com/xiaowu0162/LongMemEval)|
| *PersonalWAB*| Large Language Models Empowered Personalized Web Agents | WWW'25 | [![Home](https://img.shields.io/badge/Home-red)](https://hongrucai.github.io/PersonalWAB/) [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2410.17236) [![Github](https://img.shields.io/github/stars/HongruCai/PersonalWAB.svg?style=social&label=Github)](https://github.com/HongruCai/PersonalWAB)|
| *IMPLEXCONV*| Toward Multi-Session Personalized Conversation: A Large-Scale Dataset and Hierarchical Tree Framework for Implicit Reasoning | EMNLP'25 | [![Hugging Face Dataset Hub](https://img.shields.io/badge/Hugging%20Face-Dataset%20Hub-%23D50032)](https://huggingface.co/datasets/Kaylee0501/ImplexConv-opposed) [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2503.07018) [![Github](https://img.shields.io/github/stars/Kaylee0501/ImplexConv.svg?style=social&label=Github)](https://github.com/Kaylee0501/ImplexConv)|
| *PERSONACONVBENCH* | A Personalized Conversational Benchmark: Towards Simulating Personalized Conversations | Arxiv'25 | [![Hugging Face Dataset Hub](https://img.shields.io/badge/Hugging%20Face-Dataset%20Hub-%23D50032)](https://huggingface.co/datasets/PERSONABench/PERSONA-Bench) [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2505.14106) [![Github](https://img.shields.io/github/stars/PERSONA-bench/PERSONA.svg?style=social&label=Github)](https://github.com/PERSONA-bench/PERSONA/tree/Latest) |
| *HiCUPID* | Exploring the Potential of LLMs as Personalized Assistants: Dataset, Evaluation, and Analysis | ACL'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2506.01262) [![Github](https://img.shields.io/github/stars/12kimih/HiCUPID.svg?style=social&label=Github)](https://github.com/12kimih/HiCUPID) |
| *Persona-MME* | PersonaVLM: Long-Term Personalized Multimodal LLMs | CVPR'26 Highlight | [![Home](https://img.shields.io/badge/Home-red)](https://personavlm.github.io/) [![Hugging Face Dataset Hub](https://img.shields.io/badge/Hugging%20Face-Dataset%20Hub-%23D50032)](https://huggingface.co/datasets/ClareNie/Persona-MME) [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2604.13074) [![Github](https://img.shields.io/github/stars/MiG-NJU/PersonaVLM.svg?style=social&label=Github)](https://github.com/MiG-NJU/PersonaVLM) |
| *LaMP-QA* | LaMP-QA: A Benchmark for Personalized Long-form Question Answering | EMNLP'25 | [![Hugging Face Dataset Hub](https://img.shields.io/badge/Hugging%20Face-Dataset%20Hub-%23D50032)](https://hf.co/datasets/alireza7/LaMP-QA) [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2506.00137) [![Github](https://img.shields.io/github/stars/LaMP-Benchmark/LaMP-QA.svg?style=social&label=Github)](https://github.com/LaMP-Benchmark/LaMP-QA) |
|  *DPL* | Measuring What Makes You Unique: Difference-Aware User Modeling for Enhancing LLM Personalization | ACL'25 Findings | [![Hugging Face Dataset Hub](https://img.shields.io/badge/Hugging%20Face-Dataset%20Hub-%23D50032)](https://huggingface.co/datasets/SnowCharmQ/DPL-main) [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2503.02450) [![Github](https://img.shields.io/github/stars/SnowCharmQ/DPL.svg?style=social&label=Github)](https://github.com/SnowCharmQ/DPL) |
| *REALTALK* | REALTALK: A 21-Day Real-World Dataset for Long-Term Conversation | Arxiv'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2502.13270) [![Github](https://img.shields.io/github/stars/danny911kr/REALTALK.svg?style=social&label=Github)](https://github.com/danny911kr/REALTALK) |
| *MemBench* | MemBench: Towards More Comprehensive Evaluation on the Memory of LLM-based Agents | ACL'25 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2506.21605) [![Github](https://img.shields.io/github/stars/import-myself/Membench.svg?style=social&label=Github)](https://github.com/import-myself/Membench) |
| *PersonaMem* | Know Me, Respond to Me: Benchmarking LLMs for Dynamic User Profiling and Personalized Responses at Scale | COLM'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2504.14225) [![Github](https://img.shields.io/github/stars/danny911kr/REALTALK.svg?style=social&label=Github)](https://github.com/bowen-upenn/PersonaMem) |
| *MemoryAgentBench* | Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions | ICLR'26 | [![Hugging Face Dataset Hub](https://img.shields.io/badge/Hugging%20Face-Dataset%20Hub-%23D50032)](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench)  [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2507.05257) [![Github](https://img.shields.io/github/stars/danny911kr/REALTALK.svg?style=social&label=Github)](https://github.com/HUST-AI-HYZ/MemoryAgentBench)  |
| *PersonaLens* | PersonaLens: A Benchmark for Personalization Evaluation in Conversational AI Assistants | ACL'25 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2506.09902) [![Github](https://img.shields.io/github/stars/amazon-science/PersonaLens.svg?style=social&label=Github)](https://github.com/amazon-science/PersonaLens) |
| *Theanine* | Towards Lifelong Dialogue Agents via Timeline-based Memory Management | NAACL'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2025.naacl-long.435.pdf) [![Demo](https://img.shields.io/badge/HuggingFace-Demo-green)](https://huggingface.co/spaces/ResearcherScholar/Theanine) |
| *PrefDisco* | PrefDisco: Benchmarking Proactive Personalized Reasoning | ICLR'26 | [![Hugging Face Dataset Hub](https://img.shields.io/badge/Hugging%20Face-Dataset%20Hub-%23D50032)](https://huggingface.co/collections/stellalisy/personalized-reasoning) [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/pdf/2510.00177) [![Github](https://img.shields.io/github/stars/stellalisy/PrefDisco.svg?style=social&label=Github)](https://github.com/stellalisy/PrefDisco) |
| *MMPB* | MMPB: It’s Time for Multi-Modal Personalization | NeurIPS'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://neurips.cc/virtual/2025/loc/san-diego/poster/121766) |
| *UnifyBench* | UniCTokens: Boosting Personalized Understanding and Generation via Unified Concept Tokens (introduces UnifyBench) | NeurIPS'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://neurips.cc/virtual/2025/loc/san-diego/poster/116748) |
| *AgentRecBench* | AgentRecBench: Benchmarking LLM Agent-based Personalized Recommender Systems | NeurIPS'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://neurips.cc/virtual/2025/loc/san-diego/poster/121525) [![Hugging Face Dataset Hub](https://img.shields.io/badge/Hugging%20Face-Dataset%20Hub-%23D50032)](https://huggingface.co/datasets/SGJQovo/AgentRecBench) |
| *BenchPreS* | BenchPreS: A Benchmark for Context-Aware Personalized Preference Selectivity of Persistent-Memory LLMs | EMNLP'26 Oral | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2603.16557) |
| *BESPOKE* | BESPOKE: Benchmark for Search-Augmented Large Language Model Personalization via Diagnostic Feedback | ICML'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2509.21106) [![Github](https://img.shields.io/github/stars/augustinLib/BESPOKE.svg?style=social&label=Github)](https://github.com/augustinLib/BESPOKE) |
| *Persona2Web* | Persona2Web: Benchmarking Personalized Web Agents for Contextual Reasoning with User History | ICML'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2602.17003) |
| *APM* | APM: Evaluating Style Personalization in LLMs with Arbitrary Preference Mappings | NeurIPS'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2605.21063) |
| *PerMemBench* | Personalize-then-Store: Benchmarking and Learning Personalized Memory for Long-Horizon Agents | NeurIPS'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2605.25535) |
| *RealPref* | Towards Natural Personalization: Evaluating Long-Horizon Preference Following in Personalized User-LLM Interactions | EMNLP'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2603.04191) [![Github](https://img.shields.io/github/stars/GG14127/RealPref.svg?style=social&label=Github)](https://github.com/GG14127/RealPref) |
| *MemoryCD* | MemoryCD: Benchmarking Long-Context User Memory of LLM Agents for Lifelong Cross-Domain Personalization | EMNLP'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2603.25973) [![Github](https://img.shields.io/github/stars/AgentMemoryWorld/MemoryCD.svg?style=social&label=Github)](https://github.com/AgentMemoryWorld/MemoryCD) |
| *VIBE-Bench* | VIBE-Bench: Evaluating Personalized Large Language Models When Profiles Don't Mean Preferences | EMNLP'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2609.00921) |
| *AlpsBench* | AlpsBench: An LLM Personalization Benchmark for Real-Dialogue Memorization and Preference Alignment | SIGIR'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2603.26680) [![Github](https://img.shields.io/github/stars/jianfeix/Alps_Bench.svg?style=social&label=Github)](https://github.com/jianfeix/Alps_Bench) |
| *Personalized RewardBench* | Personalized RewardBench: Evaluating Reward Models with Human Aligned Personalization | COLM'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2604.07343) [![Github](https://img.shields.io/github/stars/Martin-qyma/Personalized-RewardBench.svg?style=social&label=Github)](https://github.com/Martin-qyma/Personalized-RewardBench) |
| *MultiSessionCollab* | MultiSessionCollab: Learning User Preferences with Memory to Improve Long-Term Collaboration | EMNLP'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2601.02702) |
| *PRAGMA* | PRAGMA: Evaluating Personalized Guidance with Memory Alignment in Lifelong Conversations | EMNLP'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2609.09664) |
| *ColdChat* | ColdChat: benchmarking large language model personalization using limited real-user interaction history | Frontiers of Computer Science'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://link.springer.com/article/10.1007/s11704-026-51716-6) |
| *RPEval* | How Does Personalized Memory Shape LLM Behavior? Benchmarking Rational Preference Utilization in Personalized Assistants | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2601.16621) [![Github](https://img.shields.io/github/stars/XueyangFeng/RPEval.svg?style=social&label=Github)](https://github.com/XueyangFeng/RPEval) |
| *APeB* | APeB: Benchmarking Personalization Ability of Large Language Model Agents | EMNLP'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2607.03162) |
| *Behavior2Trip* | Behavior2Trip: Towards Personalized Travel Planning via User Behavior Trajectory | EMNLP'26 Findings | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2608.26807) [![Github](https://img.shields.io/github/stars/BUAA-IRIP-LLM/Behavior2Trip.svg?style=social&label=Github)](https://github.com/BUAA-IRIP-LLM/Behavior2Trip) |
| *Latent Information Discovery* | Do LLMs Recognize Your Latent Preferences? A Benchmark for Latent Information Discovery in Personalized Interaction | COLM'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2510.17132) |
| *IPQA* | IPQA: A Benchmark for Core Intent Identification in Personalized Question Answering | SIGIR'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2510.23536) [![Github](https://img.shields.io/github/stars/jieyong99/IPQA.svg?style=social&label=Github)](https://github.com/jieyong99/IPQA) |
| *PCA-Bench* | Beyond Preference Following: Benchmarking Profile-Query Arbitration in Personalized Text Transformation | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.39550) |
| *Preference Epistemic Uncertainty* | Adaptive Personalization Under Preference Epistemic Uncertainty | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.40930) |
| *PrefDiag-Bench* | Diagnosing Personalization Failures in Mobile GUI Agents | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.30573) |
| *CIDER* | CIDER: A Dataset of Contextual Disclosure Boundaries for Privacy Preference Alignment | COLM'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2608.09164) [![Github](https://img.shields.io/github/stars/PEACH-Research-Lab/CIDER.svg?style=social&label=Github)](https://github.com/PEACH-Research-Lab/CIDER) |
| *MemBubble* | MemBubble: Benchmarking How Agent Memory Shapes LLM Response Diversity | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.25127) |
| *P-ContextBench* | P-ContextBench: From Personal Fact Recall to Personalized Agent Behavior | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.40959) |


## Applications

|     Name    | Paper Title | Published At | Link | Domain |
|:-------------:|:-------------:|:--------------:|:------:|:--------:|
| *HumSum* | HumSum: A Personalized Lecture Summarization Tool for Humanities Students Using LLMs | ACL Workshop'24 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2024.personalize-1.4.pdf) | Humanity |
| *LearnLens* | LearnLens: LLM-Enabled Personalised, Curriculum-Grounded Feedback with Educators in the Loop | EMNLP'25 Demo | [![Home](https://img.shields.io/badge/Home-red)](https://learnlens.co.uk/login) [![YouTube](https://img.shields.io/badge/YouTube-FF0000?logo=youtube&logoColor=white)](https://www.youtube.com/watch?v=mCUALVwDKNQ) [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2507.04295) | Education |
| Divide and Conquer | Adapting and Evaluating Multimodal Large Language Models for Adolescent Idiopathic Scoliosis Self-Management: A Divide and Conquer Framework | MLLMCP @ MICCAI'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2509.11645) | Healthcare |
| *AdImpact-RL* | Learning Personalized Ad Impact via Contextual Reinforcement Learning under Delayed Rewards | NeurIPS'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://neurips.cc/virtual/2025/loc/san-diego/poster/118550) | Advertising |
| *FreeCure* | Foundation Cures Personalization: Improving Personalized Models’ Prompt Consistency via Hidden Foundation Knowledge | NeurIPS'25 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://neurips.cc/virtual/2025/loc/san-diego/poster/118648) [![Home](https://img.shields.io/badge/Home-red)](https://yiyangcai.github.io) | Diffusion Personalization |
| *ParseJargon* | ParseJargon: Personalized Real-time Jargon Support in Online Meetings | ACL'26 Demo | [![Paper](https://img.shields.io/badge/Paper-blue)](https://aclanthology.org/2026.acl-demo.61/) [![Github](https://img.shields.io/github/stars/yifansong98/ParseJargon.svg?style=social&label=Github)](https://github.com/yifansong98/ParseJargon) | Meeting Assistance |
| *PsyEvo* | PsyEvo: A Personalized Counseling Agent That Self-Evolves at Test Time | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.02885) | Healthcare |
| *PEARL (Image Generation)* | Personalized Image Generation with Reasoning and Reflection | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2610.00737) | Image Generation |
| *PREFER* | PREFER: Personalized Review Summarization with Online Preference Learning | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2605.05911) | Review Summarization |
| *TIGER* | TIGER: Learning from Researcher Taste to Generate Tailored Research Ideas | arXiv'26 | [![Paper](https://img.shields.io/badge/Paper-blue)](https://arxiv.org/abs/2611.02234) | Research Ideation |

## Related Workshops


| Workshop Name                                         | Conference/Series | Link                                                                 |
|:-------------------------------------------------------:|:-------------------:|:----------------------------------------------------------------------:|
| The First Workshop on Personalized Generative AI @ CIKM 2023: <br> Personalization Meets Large Language Models. | CIKM'23           | [![Home](https://img.shields.io/badge/Home-red)](https://sites.google.com/view/pgai2023/home)         |
| The 1st Workshop on Personalization of Generative AI Systems | ACL'24           | [![Home](https://img.shields.io/badge/Home-red)](https://aclanthology.org/volumes/2024.personalize-1/)         |
| The 3rd Workshop on Personal Intelligence with Generative AI | WWW'25           | [![Home](https://img.shields.io/badge/Home-red)](https://generative-rec.github.io/workshop-www25/)             |
| LLM4Good: Sustainable & Trustworthy LLMs for Personalization | ACM UMAP'25     | [![Home](https://img.shields.io/badge/Home-red)](https://recsys-lab.at/llm4good/)                              |
| P13N: Personalization in Generative AI Workshop        | ICCV'25           | [![Home](https://img.shields.io/badge/Home-red)](https://p13n-workshop.github.io/)                             |
| PerFM: Personalization in the Era of Large Foundation Models        | AAAI'26           | [![Home](https://img.shields.io/badge/Home-red)](https://personalizedllm.github.io/events/perfm-aaai26/)                             |

# Citation

```bibtex
@article{liu2025survey,
  title={A Survey of Personalized Large Language Models: Progress and Future Directions},
  author={Liu, Jiahong and Qiu, Zexuan and Li, Zhongyang and Dai, Quanyu and Zhu, Jieming and Hu, Minda and Yang, Menglin and King, Irwin},
  journal={arXiv preprint arXiv:2502.11528},
  year={2025}
}
```
