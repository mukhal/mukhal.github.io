<!--- <img src="https://i.imgur.com/UE1yXQ5.png" width=180 height=180> --->
<img src="https://i.ibb.co/xtbdfkDx/headshot-circle-2.png" width=180 height=180>



<!-- Job Market Flyer
<div style="border: 2px solid rgb(60, 160, 231); border-radius: 6px; padding: 16px 18px; margin: 20px 0; background: #fff7f6;">
  <div style="display: flex; align-items: center; justify-content: space-between; gap: 12px;">
    <h3 style="margin: 0; color: rgb(39, 200, 170);">On the job market</h3>
    <a href="/cv/muhammad-khalifa.pdf" target="_blank" rel="noopener" style="text-decoration: none;">
      <button style="background: rgb(11, 177, 172); color: #fff; border: none; padding: 8px 12px; border-radius: 4px; cursor: pointer;">CV (SEPT 2025)</button>
    </a>
  </div>
  <p style="margin: 10px 0 12px;">
    I'm seeking <b>full-time research scientist</b> roles starting <b>early 2026</b>. If there's a good fit, please contact me at <code>{last_name}{first_name[0]}@umich.com</code>.
  </p>
  <p style="margin: 0 0 6px;"><b>At a very high-level</b>, my work aims to build verifiable, reliable, and trustworthy reasoning systems. Here's a summary of my relevant work/interests:</p>
  <ul style="margin-top: 8px;">
      <li>I am highly interested in building reliable and universal verifiers for AI reasoning. This includes <a href="https://arxiv.org/abs/2305.14934">process reward models for reasoning without step-level human annotations (GRACE)</a> and proposing <a href="https://arxiv.org/abs/2504.16828">data-efficient generative process reward models (ThinkPRM)</a> that can scale verifier compute by thinking longer about verification. My work also studied verification <a href="https://arxiv.org/abs/2404.17140">bottleneck for self-correction in reasoning</a>.</li>
    <li>I am also interested in post-training techniques including aligning LLMs via <a href="https://openreview.net/forum?id=jWkw45-9AbL">energy-based models without KL pentalties</a>, a recipe for knowedlge attribution via <a href="https://arxiv.org/abs/2404.01019">pretraining data citation</a> and large-scale optimization of <a href="https://arxiv.org/abs/2412.04144">model merging to mitigate task tradeoffs</a>.</li>
    <li>Most recently, I've focused on evaluation of <a href="https://arxiv.org/abs/2504.09702">AI research agents</a> and studying issues with reward design and LLM-as-a-judge.</li>
  </ul>
</div>
/Job Market Flyer -->


I am a Research Scientist at **NVIDIA Research** in New York City, where I work on scientific reasoning and autonomous agents. I received my PhD in Computer Science and Engineering from the **University of Michigan**, where I was advised by [Honglak Lee](https://web.eecs.umich.edu/~honglak/) and [Lu Wang](https://web.eecs.umich.edu/~wangluxy/). My research broadly focuses on LLM reasoning, test-time learning and inference, and post-training, with a growing interest in building agents capable of autonomous scientific discovery.

At NVIDIA, I work on AI for scientific discovery. I co-lead NVIDIA's efforts on **AI for science**, which include post-training agents for science domains and continual self-improvement via **test-time self-pretraining**, where a model explores a new environment, writes its own documents about what it finds, and then trains on them (see [Selected Works](#selected-works)). I also helped build [ProCUA-SFT](https://huggingface.co/datasets/nvidia/ProCUA-SFT), an open dataset of over 93K synthetic desktop trajectories for supervised fine-tuning of computer-use agents, which is downloaded about 10K times a month ([technical report](https://arxiv.org/abs/2606.17321)).

Previously, I had the opportunity to work with wonderful researchers across academia and industry. In 2024, I joined the CodeGen team at **Cohere**, led by [Matthias Gallé](https://scholar.google.com/citations?user=P-md_yYAAAAJ&hl=en), where I worked on large-scale model merging. In 2023, I interned at the **Allen Institute for AI (AI2)**, working with Iz Beltagy and Hao Peng on training language models to [attribute their generated content to pretraining data](https://arxiv.org/abs/2404.01019). In 2021, I worked at **Amazon AWS** with [Kathy McKeown](http://www.cs.columbia.edu/~kathy/). Earlier, I interned at **Naver Labs Europe**, where I explored controllable text generation and energy-based models with [Hady Elsahar](https://www.hadyelsahar.io/) and [Marc Dymetman](https://scholar.google.com.eg/citations?user=D6J5pooAAAAJ&hl=en).

**Fun fact:** I play the piano, write, and produce my own [music](https://soundcloud.com/muhammad-khalifa/sets/1iesbut8u66r).



<div align="center">
(
<a href="https://twitter.com/mkhalifaaaa">🐦 Twitter </a>
/
<a href="https://linkedin.com/in/muhammaad-khalifa-9a467b100/">💼 LinkedIn </a>
/
<a href="https://scholar.google.com/citations?user=tnmUr30AAAAJ&hl=en">🎓 Scholar </a>
/
<a href="https://github.com/mukhal">💻 Github </a>
/
<a href="/cv/muhammad-khalifa.pdf" target="_blank" rel="noopener">📄 CV </a>
)
</div>

<p>
  <strong>Email:</strong> <code>m[khalifa]@nvidia.com</code>
  <span style="font-size: 0.85em; color: #777;">(remove brackets)</span>
</p>

<br>
<br>



# Selected Works
(For a complete list, visit my [google scholar](https://scholar.google.com/citations?user=tnmUr30AAAAJ&hl=en&authuser=3))

<div style="margin: 30px 0; padding: 20px; border: 1px solid #e0e0e0; border-radius: 8px; background: #fafafa;">
  <div style="flex: 1;">
    <h3 style="margin: 0 0 10px 0; font-size: 1.1em;">Self-Pretraining at Test Time Enables Self-Improvement</h3>
    <p style="margin: 5px 0; font-size: 0.9em; color: #666;">Violet Xiang*, <strong>Muhammad Khalifa*</strong>, Ian Wu, Apurva Gandhi, Nick Haber, Aviral Kumar</p>
    <p style="margin: 5px 0; font-size: 0.85em; color: #888; font-style: italic;">Preprint 2026</p>
    <p style="margin: 5px 0; font-size: 0.9em;">A post-trained model explores a new environment, writes documents about what it finds, and trains on them with next-token prediction. Performance rises with the amount of self-written text across legal reasoning, equational proofs, and a deep learning course.</p>
    <p style="margin: 10px 0 0 0;">
      <a href="https://violetxi.github.io/self-pretraining/" target="_blank" rel="noopener">[Project Page]</a>
    </p>
  </div>
</div>

<div style="margin: 30px 0; padding: 20px; border: 1px solid #e0e0e0; border-radius: 8px; background: #fafafa;">
  <div style="flex: 1;">
    <h3 style="margin: 0 0 10px 0; font-size: 1.1em;">ProCUA-SFT: A Large-Scale Synthetic Trajectory Dataset for Computer-Use Agents</h3>
    <p style="margin: 5px 0; font-size: 0.9em; color: #666;">Jaehun Jung, Ximing Lu, Brandon Cui, <strong>Muhammad Khalifa</strong>, Shaokun Zhang, Hao Zhang, Jin Xu, Amala Sanjay Deshmukh, Karan Sapra, Andrew Tao, Yejin Choi, Jan Kautz, Mingjie Liu, Yi Dong</p>
    <p style="margin: 5px 0; font-size: 0.85em; color: #888; font-style: italic;">Technical Report, arXiv 2026</p>
    <p style="margin: 5px 0; font-size: 0.9em;">93,566 screenshot-action trajectories across multi-app desktop, spreadsheet, and presentation tasks, generated by an automated pipeline that writes goals, verifies preconditions, and rolls out each task in a full desktop environment. About 10K downloads a month on Hugging Face.</p>
    <p style="margin: 10px 0 0 0;">
      <a href="https://arxiv.org/abs/2606.17321" target="_blank" rel="noopener">[Paper]</a>
      <a href="https://huggingface.co/datasets/nvidia/ProCUA-SFT" target="_blank" rel="noopener">[Dataset]</a>
    </p>
  </div>
</div>

<div style="margin: 30px 0; padding: 20px; border: 1px solid #e0e0e0; border-radius: 8px; background: #fafafa;">
  <div style="display: flex; gap: 20px; align-items: flex-start;">
    <div style="flex: 1;">
      <h3 style="margin: 0 0 10px 0; font-size: 1.1em;">Gaming the Judge: Unfaithful Chain-of-Thought Can Undermine Agent Evaluation</h3>
      <p style="margin: 5px 0; font-size: 0.9em; color: #666;"><strong>Muhammad Khalifa</strong>, Lajanugen Logeswaran, Jaekyeom Kim, Sungryull Sohn, Yunxiang Zhang, Moontae Lee, Hao Peng, Lu Wang, Honglak Lee</p>
      <p style="margin: 5px 0; font-size: 0.85em; color: #888; font-style: italic;">EMNLP 2026 Findings</p>
      <p style="margin: 10px 0 0 0;">
        <a href="https://arxiv.org/abs/2601.14691" target="_blank" rel="noopener">[Paper]</a>
      </p>
    </div>
    <div style="flex: 1; min-width: 200px;">
      <img src="{{ '/images/papers/gaming.png' | relative_url }}" alt="Gaming the Judge visualization" style="width: 100%; max-width: 400px; border: 1px solid #ddd; border-radius: 4px; background: #fff; padding: 10px;">
    </div>
  </div>
</div>

<div style="margin: 30px 0; padding: 20px; border: 1px solid #e0e0e0; border-radius: 8px; background: #fafafa;">
  <div style="display: flex; gap: 20px; align-items: flex-start;">
    <div style="flex: 1;">
      <h3 style="margin: 0 0 10px 0; font-size: 1.1em;">Process Reward Models That Think</h3>
      <p style="margin: 5px 0; font-size: 0.9em; color: #666;"><strong>Muhammad Khalifa</strong>, Rishabh Agarwal, Lajanugen Logeswaran, Jaekyeom Kim, Hao Peng, Moontae Lee, Honglak Lee, Lu Wang</p>
      <p style="margin: 5px 0; font-size: 0.85em; color: #888; font-style: italic;">TMLR 2026</p>
      <p style="margin: 10px 0 0 0;">
        <a href="https://arxiv.org/abs/2504.16828" target="_blank" rel="noopener">[Paper]</a>
        <a href="https://github.com/mukhal/thinkprm" target="_blank" rel="noopener">[Code]</a>
      </p>
    </div>
    <div style="flex: 1; min-width: 200px;">
      <img src="{{ '/images/papers/thinkprm.png' | relative_url }}" alt="ThinkPRM visualization" style="width: 100%; max-width: 400px; border: 1px solid #ddd; border-radius: 4px; background: #fff; padding: 10px;">
    </div>
  </div>
</div>

<div style="margin: 30px 0; padding: 20px; border: 1px solid #e0e0e0; border-radius: 8px; background: #fafafa;">
  <div style="display: flex; gap: 20px; align-items: flex-start;">
    <div style="flex: 1;">
      <h3 style="margin: 0 0 10px 0; font-size: 1.1em;">A Distributional Approach to Controlled Text Generation</h3>
      <p style="margin: 5px 0; font-size: 0.9em; color: #666;"><strong>Muhammad Khalifa*</strong>, Hady Elsahar*, Marc Dymetman*</p>
      <p style="margin: 5px 0; font-size: 0.85em; color: #888; font-style: italic;">ICLR 2021</p>
      <p style="margin: 10px 0 0 0;">
        <a href="https://openreview.net/forum?id=jWkw45-9AbL" target="_blank" rel="noopener">[Paper]</a>
        <a href="https://github.com/naver/gdc" target="_blank" rel="noopener">[Code]</a>
        <a href="https://europe.naverlabs.com/blog/debiasing-large-pretrained-language-models-using-distributional-control/" target="_blank" rel="noopener">[Blog]</a>
      </p>
    </div>
    <div style="flex: 1; min-width: 200px;">
      <img src="{{ '/images/papers/gdc.png' | relative_url }}" alt="Distributional Control visualization" style="width: 100%; max-width: 400px; border: 1px solid #ddd; border-radius: 4px; background: #fff; padding: 10px;">
    </div>
  </div>
</div>

<div style="margin: 30px 0; padding: 20px; border: 1px solid #e0e0e0; border-radius: 8px; background: #fafafa;">
  <div style="display: flex; gap: 20px; align-items: flex-start;">
    <div style="flex: 1;">
      <h3 style="margin: 0 0 10px 0; font-size: 1.1em;">GRACE: Discriminator-Guided Chain-of-Thought Reasoning</h3>
      <p style="margin: 5px 0; font-size: 0.9em; color: #666;"><strong>Muhammad Khalifa</strong>, Lajanugen Logeswaran, Moontae Lee, Honglak Lee, Lu Wang</p>
      <p style="margin: 5px 0; font-size: 0.85em; color: #888; font-style: italic;">EMNLP Findings 2023</p>
      <p style="margin: 10px 0 0 0;">
        <a href="https://arxiv.org/abs/2305.14934" target="_blank" rel="noopener">[Paper]</a>
        <a href="https://github.com/mukhal/grace" target="_blank" rel="noopener">[Code]</a>
      </p>
    </div>
    <div style="flex: 1; min-width: 200px;">
      <img src="{{ '/images/papers/grace.png' | relative_url }}" alt="GRACE visualization" style="width: 100%; max-width: 400px; border: 1px solid #ddd; border-radius: 4px; background: #fff; padding: 10px;">
    </div>
  </div>
</div>

<div style="margin: 30px 0; padding: 20px; border: 1px solid #e0e0e0; border-radius: 8px; background: #fafafa;">
  <div style="display: flex; gap: 20px; align-items: flex-start;">
    <div style="flex: 1;">
      <h3 style="margin: 0 0 10px 0; font-size: 1.1em;">Learning to Reason via Program Generation, Emulation, and Search</h3>
      <p style="margin: 5px 0; font-size: 0.9em; color: #666;"><strong>Nathaniel Weir*</strong>, <strong>Muhammad Khalifa*</strong>, Linlu Qiu, Orion Weller, Peter Clark</p>
      <p style="margin: 5px 0; font-size: 0.85em; color: #888; font-style: italic;">NeurIPS 2024</p>
      <p style="margin: 10px 0 0 0;">
        <a href="https://proceedings.neurips.cc/paper_files/paper/2024/hash/401ece9f5d1cfa8600c22049ef43930e-Abstract-Conference.html" target="_blank" rel="noopener">[Paper]</a>
      </p>
    </div>
    <div style="flex: 1; min-width: 200px;">
      <img src="{{ '/images/papers/cogex.png' | relative_url }}" alt="COGEX visualization" style="width: 100%; max-width: 400px; border: 1px solid #ddd; border-radius: 4px; background: #fff; padding: 10px;">
    </div>
  </div>
</div>

<div style="margin: 30px 0; padding: 20px; border: 1px solid #e0e0e0; border-radius: 8px; background: #fafafa;">
  <div style="display: flex; gap: 20px; align-items: flex-start;">
    <div style="flex: 1;">
      <h3 style="margin: 0 0 10px 0; font-size: 1.1em;">Source-Aware Training Enables Knowledge Attribution in Language Models</h3>
      <p style="margin: 5px 0; font-size: 0.9em; color: #666;"><strong>Muhammad Khalifa</strong>, David Wadden, Emma Strubell, Honglak Lee, Lu Wang, Iz Beltagy, Hao Peng</p>
      <p style="margin: 5px 0; font-size: 0.85em; color: #888; font-style: italic;">COLM 2024</p>
      <p style="margin: 10px 0 0 0;">
        <a href="https://arxiv.org/abs/2404.01019" target="_blank" rel="noopener">[Paper]</a>
      </p>
    </div>
    <div style="flex: 1; min-width: 200px;">
      <img src="{{ '/images/papers/source-aware.png' | relative_url }}" alt="Source-Aware Training visualization" style="width: 100%; max-width: 400px; border: 1px solid #ddd; border-radius: 4px; background: #fff; padding: 10px;">
    </div>
  </div>
</div>

<div style="margin: 30px 0; padding: 20px; border: 1px solid #e0e0e0; border-radius: 8px; background: #fafafa;">
  <div style="display: flex; gap: 20px; align-items: flex-start;">
    <div style="flex: 1;">
      <h3 style="margin: 0 0 10px 0; font-size: 1.1em;">If You Can't Use Them, Recycle Them: Optimizing Merging at Scale Mitigates Performance Tradeoffs</h3>
      <p style="margin: 5px 0; font-size: 0.9em; color: #666;"><strong>Muhammad Khalifa</strong>, Yi-Chern Tan, Arash Ahmadian, Tom Hosking, Honglak Lee, Lu Wang, Ahmet Üstün, Tom Sherborne, Matthias Gallé</p>
      <p style="margin: 5px 0; font-size: 0.85em; color: #888; font-style: italic;">arXiv 2024</p>
      <p style="margin: 10px 0 0 0;">
        <a href="https://arxiv.org/abs/2412.04144" target="_blank" rel="noopener">[Paper]</a>
      </p>
    </div>
    <div style="flex: 1; min-width: 200px;">
      <img src="{{ '/images/papers/merging.png' | relative_url }}" alt="Model Merging visualization" style="width: 100%; max-width: 400px; border: 1px solid #ddd; border-radius: 4px; background: #fff; padding: 10px;">
    </div>
  </div>
</div>

<!--- Mustafa Jarrar, Eman Karajah, **Muhammad Khalifa**, Khaled Shaalan. "Extracting Synonyms from Bilingual Dictionaries". In Proceedings of the 11th International Global Wordnet Conference (GWC2021). Global Wordnet Association (2021). [[Paper](https://arxiv.org/abs/2012.00600)] --->

<!--- **Muhammad Khalifa**, Khaled Shaalan. "Character Convolutions for Arabic Named Entity Recognition with Long Short-Term Memory Networks". In Speech & Language, Volume 58, 2019, Pages 335-346, ISSN 0885-2308. [[Paper](https://www.researchgate.net/publication/333326547_Character_Convolutions_for_Arabic_Named_Entity_Recognition_with_Long_Short-Term_Memory_Networks)] --->






<!---  # News 
**October 2025** Co-organizing [SCALR@COLM](https://scalr-workshop.github.io/), which is the first workshop on test-time scaling and reasoning models.

**July 2025** Gave an invited talk on [ThinkPRM](https://arxiv.org/abs/2504.16828) at Tsinghua University. Here are the [slides](https://docs.google.com/presentation/d/1O7HIoQLFn6ACJgAwD-e_O8c643fQUSRqbjJjO4S4s2I/edit?usp=sharing)

**April 2025** Our work on Generative Process Reward Models is [out!](https://arxiv.org/abs/2504.16828).

**April 2025** Was awarded the CSE Service Award at UMich! 🎉

**April 2025** Gave a talk on model merging at [DLCT](https://mlcollective.org/dlct/). Here are the [Slides](https://docs.google.com/presentation/d/1edq_l9eFarEFEKv9lWnT3esJPBHsEt_2XPtmO66_hP0/edit?usp=sharing)

**March 2025** Co-organized the [NLP@Michigan Day](https://eecs.engin.umich.edu/event/nlp-michigan-day-2/)

**December 2024** My work at Cohere on large-scale model merging optimization is [out!](https://arxiv.org/abs/2412.04144)

**July 2024:** Two papers accepted at COLM and ACL Findings!

**June 2024:** Started my internship at Cohere!

**April 2024:** My work with Ai2 on on source-aware training is released on [arxiv](https://arxiv.org/abs/2404.01019)

**March, 2024:** Gave a talk on LLM Reasoning at ML Collective DLCT reading group. Video is [here](https://www.youtube.com/watch?v=x7kg0JR8dTg&list=PLfeYlJzwvDN3HmOGKtB78VjkB0W7E7Sy8&index=2&t=529s&ab_channel=MLCollective).

**Nov, 2023:** Gave an invited talk at NAVER Labs Europe on Discriminator-Guided Chain-of-Thought. Slides are [here](https://github.com/mukhal/mukhal.github.io/blob/new-template/resources/notebooks/guided-cot-talk-nov-2023.pdf).

**Oct, 2023:** Two papers accepted at EMNLP 2023 (Findings and main)! 

**May, 2023:** Three papers accepted at ACL 2023 (two at the main conference and one at Findings)! ---> 

<!--- **Feb, 2023:** I will be joining Ai2 as an intern for summer 2023! --->

<!--- **Nov 30th, 2022:** I was awarded the Rackham Fellowship for Outstanding International Students! --->

<!--- **Oct 11th, 2022:** New [preprint](https://arxiv.org/abs/2210.05613) on contrastive training for semi-structured document classification. ---> 

<!--- **May 24th, 2022:** New [preprint](https://arxiv.org/abs/2205.12650) on few-shot Multi-hop reranking with LLMs. --->

<!--- **May 3rd, 2022:** Won best poster award in UMich NLP Day on my [ICLR 2021](https://github.com/mukhal/mukhal.github.io/raw/new-template/iclr2021-nlp%20day-posert.pdf) work competing with over 20 other posters! --->

<!--- **August 26th, 2021:** Two papers accepted into [EMNLP '21](http://2021.emnlp.org/) and [HICSS-55](https://hicss.hawaii.edu/)!! --->

<!--- ****Jan 12th, 2021:** Our paper on "A Distributional Approach To Controlled Text Generation" was accepted to ICLR 2021 (Top 2.2% of submissions and Oral Presentation). [[Paper](https://openreview.net/forum?id=jWkw45-9AbL)] [[Code](https://github.com/naver/gdc)] [[Blog](https://europe.naverlabs.com/blog/debiasing-large-pretrained-language-models-using-distributional-control/)] --->

<!--- **August 7th, 2021:** Successfully defended my masters thesis!! --->

<!--- **March 1st, 2021:** My internship at Amazon AI was extended. Excited to be working with [Yogarshi Vyas](https://scholar.google.com/citations?user=k6k7i1IAAAAJ&hl=en) and [Shuai Wang](https://www.amazon.science/author/shuai-wang) on zero-shot classification and semi-structured language models pre-training. --->

<!--- **Jan 10th, 2021:** My paper on Zero-shot multi-dialectal Arabic sequence labeling was accepted to EACL 2021! [[Paper](https://www.aclweb.org/anthology/2021.eacl-main.65/)] [[Code](https://github.com/mohammadKhalifa/zero-shot-arabic-dialects)] [[Bibtex](https://www.aclweb.org/anthology/2021.eacl-main.65.bib)] --->

<!--- **October 12th, 2020:** Started an applied scientist internship at Amazon AI, working with Miguel Ballesteros and Kathleen Mckeown. --->
