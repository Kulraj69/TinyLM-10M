# TinyLM-10M — 200M-token milestone comparison

9,999,040 parameters; WikiText-103 raw v1; Apple M4 / MLX; BF16 compute and FP32 parameters.
All token counts are cumulative sampled training positions (including the pilot), not unique corpus tokens.
Validation uses the same held-out split; loss is natural-log cross-entropy. For each milestone the closest scheduled generation is paired with an evaluation at the same step. Each update sees 1,024 tokens. Pending rows are not estimates.

| Target | Actual tokens | Step | Validation loss | Perplexity | Top-1 | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 6.144M | 6,144,000 | 6,000 | 4.5440 | 94.06 | 22.62% | recorded |
| 25M | 25,600,000 | 25,000 | 3.8571 | 47.33 | 31.99% | recorded |
| 50M | 51,200,000 | 50,000 | — | — | — | pending |
| 100M | 102,400,000 | 100,000 | — | — | — | pending |
| 200M | 200,000,512 | 195,313 | — | — | — | pending |

## Raw text generation

Identical four prompts, seed 123–126 respectively, temperature 0.8, top-k 40, 60 generated tokens. Outputs are verbatim, including errors. These samples are next-token continuations, not fact-checked answers.

### 6.144M target — 6,144,000 tokens

**Prompt:** The history of India

~~~~text
 . This was to be the first time , which was built on 150 and the Ironzea ( the Ryosligo ) . 

 = = = Pressing = = 

 The Lower Voice of AV. Fairman ( Sahu
~~~~

**Prompt:** The Moon is

~~~~text
 a small cel of the water and the upper side of M @-@ 77 . The other was still unfined by the same time , was to fast the water . The druce was also also known as aft of the crisb . 
 An " The Galent
~~~~

**Prompt:** In the early twentieth century

~~~~text
 the Rowlonelodas and Bolan ( Raino ) which had previously a vomedenosaurant , the Menujirou ( Nicaoza ( 1976 ) . The Mobezini ( 1973 )
~~~~

**Prompt:** Scientists discovered that

~~~~text
 has been in which components . 
 In the other article , the psexts of the GMUN , as AMO , for the AS @-@ 0 @-@ 8MO , and @-@ 1 @-@ 6 @-@ 409 @-@ 9 . 

 = = = Re
~~~~

### 25M target — 25,600,000 tokens

**Prompt:** The history of India

~~~~text
 was made a short time of his death , however , and in June , he was still a crowd of the people on the basis of his life and a crowd of a group of harsh . 
 When asked about the time , after the family moved to the sie
~~~~

**Prompt:** The Moon is

~~~~text
 considered a major role in a well @-@ known as a sandalogen in the east , and has been reportedly used as a result of a new spore , the truck of the sandalogen can be used by two volcanic segregation and is
~~~~

**Prompt:** In the early twentieth century

~~~~text
 , such as the Lion of Dalphy and Dalphy , at the Lion of Sportsan 's Lion , and the Lion of the Lion of Dalphy . By the start of the game were played into the game , the title team
~~~~

**Prompt:** Scientists discovered that

~~~~text
 P.171 was an area of a small areas such as the Camilian and Camilia . Others found that the name of The Luciology was not recorded at the Camilia Arabicus after a short period of time . Signific
~~~~
