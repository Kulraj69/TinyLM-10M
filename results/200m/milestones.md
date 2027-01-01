# TinyLM-10M — 200M-token milestone comparison

9,999,040 parameters; WikiText-103 raw v1; Apple M4 / MLX; BF16 compute and FP32 parameters.
All token counts are cumulative sampled training positions (including the pilot), not unique corpus tokens.
Validation uses the same held-out split; loss is natural-log cross-entropy. For each milestone the closest scheduled generation is paired with an evaluation at the same step. Each update sees 1,024 tokens. Pending rows are not estimates.

| Target | Actual tokens | Step | Validation loss | Perplexity | Top-1 | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 6.144M | 6,144,000 | 6,000 | 4.5440 | 94.06 | 22.62% | recorded |
| 25M | 25,600,000 | 25,000 | 3.8571 | 47.33 | 31.99% | recorded |
| 50M | 51,200,000 | 50,000 | 3.6683 | 39.19 | 34.21% | recorded |
| 100M | 102,400,000 | 100,000 | 3.4843 | 32.60 | 37.13% | recorded |
| 200M | 200,000,512 | 195,313 | 3.2696 | 26.30 | 40.08% | recorded |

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

### 50M target — 51,200,000 tokens

**Prompt:** The history of India

~~~~text
 's music for Vitah . 

 = = = Personal life = = = 

 At the time of the time the American had been punished , there was an important offensive for the World War II . The Personal Protestant Potter ,
~~~~

**Prompt:** The Moon is

~~~~text
 the first named after the fourth season of the season of Dutch Eastpoint on December 10 ; they are named the " Food Moon . It 's the most common for that in the first season of season , which was the first season in the second season ( and a three @-@ year
~~~~

**Prompt:** In the early twentieth century

~~~~text
 to be the youngest of their life . 

 = = = Emergiving = = = 

 The Burns began to use an ethnological branch of fish , as well as an amateur , and the stresses of fish , are sp
~~~~

**Prompt:** Scientists discovered that

~~~~text
 species may lead in most small eggs or eggs or laboratory species . 

 = = Fossil record = = 

 Baccohe is known from the species of the Eggs . It is a species of Eggs , but is sometimes described to
~~~~

### 100M target — 102,400,000 tokens

**Prompt:** The history of India

~~~~text
 . Directorship in India were also unfaved . 

 = = = Feeding = = = 


 = = = Bachelor = = = 

 The American Civil War 'd @-@ Freed Authority of India has been
~~~~

**Prompt:** The Moon is

~~~~text
 known by a bacon , and a bacon . The bacon is cooler than the bacon . 


 = Alan Dick = 

 Alan Dick ( / ˈʈˈlˈoəsə
~~~~

**Prompt:** In the early twentieth century

~~~~text
 , in which they had the hiller in the area , and there is a decline of the nudel and shocked . 

 = = = = Cathedle = = = = 

 Piple of the frontal brick was made up of h
~~~~

**Prompt:** Scientists discovered that

~~~~text
 that the split molecular compounds have a " molecular solution " , which could not be used to solmate the deficitation . 
 In the skeleton of the skeleton of Kartha , the molecular
~~~~

### 200M target — 200,000,512 tokens

**Prompt:** The history of India

~~~~text
 . His only major player in the Round 2 was the Poker , the NBA and the NBA all @-@ time in the NBA Draft . He played the NBA and New Zealand before the season 's Giants win the NBA
~~~~

**Prompt:** The Moon is

~~~~text
 named after NOK 2 @.@ 5 million ( US $ 11 million ) . 

 = = = Setting = = = 

 During the setting of Sagy Mountain , a spacecraft branch of the game , the Sandy Mountain has been
~~~~

**Prompt:** In the early twentieth century

~~~~text
 . It is found that a fresh taste of fresh tricia ( Abery ) is perpendicular , in a single fresh taste of a fresh taste or " frug " . The spores tig
~~~~

**Prompt:** Scientists discovered that

~~~~text
 bonding of a waitress may be seen to be misrepresented in the petroleum chain . This may also be true to the lithium chain of a waitressa ( " petroleum " ) ,
~~~~

## Final held-out test

Loss: 3.2232; perplexity: 25.11; top-1 accuracy: 40.58%.
