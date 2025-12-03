# multi_claim_cosine_analysis.py

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


# -------------------------------------------------
# 1. DATA: ALL claims in here
# -------------------------------------------------


CLAIMS = {
    "gmoCrops": {
        "label": "Genetically modified crops are a bad idea.",
        "pro": [
            # PRO1 — Unknown long-term health effects
            [
                "Genetically modified crops raise concerns due to unknown long-term health effects, potentially posing risks to consumers and the environment.",
                "The use of genetically modified crops is worrisome because of the uncertainty surrounding long-term health effects, which could have detrimental impacts on both people and the ecosystem.",
                "Unknown long-term health effects associated with genetically modified crops are a cause for concern, as they could lead to unforeseen negative consequences for public health and the environment.",
                "Concerns about unknown long-term health effects make genetically modified crops a risky choice, with potential implications for human well-being and ecological stability.",
                "The uncertainty regarding long-term health effects from genetically modified crops is worrying, as it may pose significant threats to both consumer safety and environmental integrity.",
                "Genetically modified crops present risks linked to unknown long-term health effects, raising serious questions about their impact on human health and the natural world."
            ],

            # PRO2 — Increased pesticide use
            [
                "Genetically modified crops have led to increased pesticide use, posing a threat to the environment and human health.",
                "The widespread adoption of genetically modified crops has resulted in higher pesticide usage, with potential negative impacts on the environment and human well-being.",
                "One concerning outcome of genetically modified crops is the escalation in pesticide use, raising environmental and health concerns.",
                "Increased pesticide use is a significant downside of genetically modified crops, with potential detrimental effects on both the environment and human health.",
                "Genetically modified crops have contributed to elevated pesticide usage, presenting risks to the environment and human health.",
                "A key issue with genetically modified crops is the rise in pesticide application, which can have adverse consequences for both the environment and human health."
            ],

            # PRO3 — Corporate control over the food supply
            [
                "The prevalence of genetically modified crops gives corporations excessive control over the food supply, impacting small farmers and global food security.",
                "Corporate control over the food supply is a major issue with genetically modified crops, affecting small farmers and global food security.",
                "Genetically modified crops contribute to corporate control over the food supply, which has negative implications for small farmers and global food security.",
                "The corporate influence on the food supply through genetically modified crops negatively affects small farmers and global food security.",
                "Corporate dominance in the food supply chain due to genetically modified crops poses a threat to small farmers and global food security.",
                "One of the main concerns with genetically modified crops is their role in giving corporations excessive control over the food supply, impacting small farmers and global food security."
            ],

            # PRO4 — Ethical concerns about altering nature
            [
                "There are ethical concerns about altering nature through genetic modification, raising questions about our responsibility towards the environment and future generations.",
                "The alteration of nature through genetic modification raises ethical concerns regarding our responsibility towards the environment and future generations.",
                "Genetic modification raises ethical concerns about altering nature and our responsibility towards the environment and future generations.",
                "Many express ethical concerns about altering nature through genetic modification, questioning our responsibility towards the environment and future generations.",
                "The ethical implications of altering nature through genetic modification spark questions about our responsibility towards the environment and future generations.",
                "Altering nature through genetic modification raises ethical concerns, prompting questions about our responsibility towards the environment and future generations."
            ],

            # PRO5 — Loss of biodiversity
            [
                "The widespread adoption of genetically modified crops contributes to the loss of biodiversity, posing a threat to the delicate balance of ecosystems.",
                "Genetically modified crops can lead to loss of biodiversity, which is detrimental to the overall health and resilience of ecosystems.",
                "Loss of biodiversity is a major concern associated with the widespread cultivation of genetically modified crops, impacting various species and ecosystem stability.",
                "The introduction of genetically modified crops has been linked to significant loss of biodiversity, presenting risks to various plant and animal species.",
                "One concerning consequence of genetically modified crops is the loss of biodiversity, disrupting ecological harmony and endangering numerous species.",
                "The use of genetically modified crops raises concerns about loss of biodiversity, potentially leading to negative impacts on ecosystems and wildlife."
            ],

            # PRO6 — Superweeds and resistance
            [
                "Genetically modified crops can lead to the creation of superweeds, which can outcompete other plants and disrupt ecosystems.",
                "The potential for creating superweeds is a major concern with genetically modified crops, as they can become resistant to herbicides and pose a threat to biodiversity.",
                "One of the risks associated with genetically modified crops is the development of superweeds, which could have detrimental effects on natural habitats and agricultural productivity.",
                "The possibility of creating superweeds is a significant drawback of genetically modified crops, as it could lead to ecological imbalances and reduced crop yields.",
                "The creation of superweeds is a real concern when it comes to genetically modified crops, as their resistance to herbicides can have far-reaching consequences for farming practices.",
                "Genetically modified crops’ potential for creating superweeds raises important questions about their long-term impact on the environment and food security."
            ]
        ],
        "con": [
            # CON1 — Increased crop yield
            [
                "Genetically modified crops have been shown to significantly increase crop yield, helping farmers produce more food on the same amount of land.",
                "Increased crop yield is a key benefit of genetically modified crops, allowing for more efficient use of agricultural resources and addressing food scarcity.",
                "By boosting crop yield, genetically modified crops play a crucial role in meeting the rising demand for food and alleviating hunger worldwide.",
                "The ability of genetically modified crops to enhance crop yield has positive implications for global food production and sustainability efforts.",
                "Genetically modified crops’ capacity to increase crop yield offers a promising solution to enhance food security amidst population growth and climate uncertainties.",
                "With their heightened crop yield potential, genetically modified crops contribute to ensuring an adequate food supply while minimising environmental impact."
            ],

            # CON2 — Reduced need for pesticides
            [
                "Genetically modified crops help reduce the need for pesticides, leading to a decrease in harmful chemical exposure for farmers and consumers.",
                "By reducing the need for pesticides, genetically modified crops contribute to a healthier environment for both farmers and consumers.",
                "The reduced need for pesticides in genetically modified crops means less exposure to harmful chemicals for farmers and consumers.",
                "One of the benefits of genetically modified crops is their ability to minimise the use of pesticides, resulting in decreased chemical exposure for farmers and consumers.",
                "Genetically modified crops offer a solution by decreasing the reliance on pesticides, thereby lowering chemical exposure levels for both farmers and consumers.",
                "With reduced need for pesticides, genetically modified crops play a crucial role in minimising chemical exposure risks for farmers and consumers."
            ],

            # CON3 — Lower production costs & affordability
            [
                "Genetically modified crops help lower production costs, making food more affordable for everyone.",
                "Lower production costs due to genetically modified crops mean more affordable food for consumers globally.",
                "By reducing production costs, genetically modified crops make it possible to offer more affordable food to people around the world.",
                "The lower production costs of genetically modified crops contribute to making food prices more accessible for consumers worldwide.",
                "Thanks to lower production costs enabled by genetically modified crops, food becomes more affordable for people everywhere.",
                "With lower production costs from genetically modified crops, food prices are kept in check for consumers across the globe."
            ],

            # CON4 — Improved shelf life & reduced waste
            [
                "Genetically modified crops with improved shelf life help reduce food waste and ensure a longer availability of fresh produce for consumers.",
                "The extended shelf life of genetically modified crops means less food is wasted, contributing to a more sustainable food supply.",
                "Improved shelf life in genetically modified crops leads to reduced spoilage, resulting in more nutritious produce available for consumption.",
                "With improved shelf life, genetically modified crops play a role in minimising food waste and providing a longer window for consumers to access fresh produce.",
                "Genetically modified crops’ enhanced shelf life helps combat food waste while maintaining the nutritional value of the produce for consumers.",
                "By extending the availability of nutritious produce, improved shelf life in genetically modified crops addresses food scarcity concerns and contributes to better resource utilisation."
            ],

            # CON5 — Drought and pest resistance
            [
                "The drought and pest resistance of genetically modified crops can help farmers mitigate the impact of climate change on agriculture.",
                "Genetically modified crops with drought and pest resistance traits offer a promising solution for food security in challenging environmental conditions.",
                "Drought- and pest-resistant genetically modified crops have the potential to increase crop yields and ensure global food security.",
                "With their drought and pest resistance, genetically modified crops can play a key role in addressing agricultural challenges posed by climate change.",
                "The development of genetically modified crops with drought and pest resistance traits is crucial for ensuring sustainable agricultural practices in the face of climate-related challenges.",
                "Drought- and pest-resistant genetically modified crops demonstrate a scientific innovation that can contribute to global efforts to address food scarcity amidst changing environmental conditions."
            ],

            # CON6 — Enhanced nutritional content
            [
                "Genetically modified crops with enhanced nutritional content can help address malnutrition and dietary deficiencies in many regions around the world.",
                "The enhanced nutritional content of genetically modified crops has the potential to improve public health by providing essential nutrients to populations in need.",
                "Enhanced nutritional content in genetically modified crops offers a promising solution to combat malnutrition and promote better dietary health globally.",
                "By enhancing nutritional content, genetically modified crops can play a crucial role in addressing food insecurity and improving overall nutrition levels.",
                "The enhanced nutritional content of genetically modified crops presents an opportunity to tackle global malnutrition challenges effectively.",
                "With their enhanced nutritional content, genetically modified crops have the potential to make significant contributions to addressing malnutrition worldwide."
            ]
        ]
    },

    "aiSchools": {
        "label": "AI technology like ChatGPT should be banned for use in schools.",
        "pro": [
            # PRO1 — Erodes critical thinking
            [
                "If every essay or school project can just be generated by ChatGPT, students lose the ability to think for themselves.  AI use reduces students' critical thinking skills.",
                "Relying on ChatGPT doesn’t make kids smarter — it just makes them dependent. You can’t develop genuine reasoning skills if a chatbot does all the reasoning for you.",
                "Students are learning how to ask ChatGPT questions instead of learning how to answer them. That’s not critical thinking — that’s outsourcing thought.",
                "When every answer is one click away, critical thinking stops evolving. We’re creating a generation of great prompters, not great thinkers.",
                "Using AI to ‘help’ with essays just shortcuts a key part of learning — developing critical thinking skills.",
                "Once students realise ChatGPT will always produce something ‘good enough’, why would they ever bother thinking critically again?"
            ],

            # PRO2 — Academic dishonesty
            [
                "Teachers can’t tell anymore if an essay was written by a student or by ChatGPT. The grading system’s falling apart when half the submissions are AI-generated.",
                "ChatGPT has made plagiarism invisible — it’s not just copying text now, it’s copying the thinking process itself.",
                "There’s no real way to know what’s genuine work anymore, and that’s unfair to the students who actually do the work.",
                "Detection tools can’t keep up, and students know it. Cheating’s become way too easy when the risk of being caught is almost zero.",
                "When AI can write perfect essays instantly, grades start reflecting who used the best prompt, not who actually learned anything.",
                "Academic integrity used to mean something — now it’s about who can get the AI to sound most human."
            ],

            # PRO3 — Unequal access
            [
                "Banning AI might be the only fair option — not every student can afford premium AI tools or even a reliable device. It’s just another way privilege wins.",
                "Wealthier students have faster internet, better laptops, and paid AI subscriptions. That’s not innovation, that’s inequality disguised as progress.",
                "If schools allow AI, they’re basically rewarding privilege — some kids get a 24/7 AI tutor, others get nothing.",
                "It’s easy to say ‘teach AI literacy’ when your Wi-Fi actually works. That’s not reality for a lot of students.",
                "You can’t call this the ‘future of learning’ when only students from well-off families can access it properly.",
                "AI in classrooms sounds modern, but really it’s widening the gap between those who can afford help and those who can’t."
            ],

            # PRO4 — Misinformation risk
            [
                "ChatGPT makes up fake facts and sources all the time — students quoting made-up studies in essays is a huge misinformation risk.",
                "AI doesn’t actually know things — it just predicts what sounds right. That’s a recipe for misinformation in schools.",
                "When students rely on ChatGPT, they stop verifying and start trusting. That’s not critical learning — it’s acceptance of misinformation.",
                "It’s scary how confidently wrong AI can be. Teachers can’t correct a thousand mini-hallucinations coming from a bot. ",
                "If schools treat ChatGPT as a learning aid, they’re basically normalising learning from a confident liar that produces misinformation.",
                "We already have fake news; now we’re adding fake homework to the mix. A misinformation epidemic is brewing in classrooms using AI."
            ],

            # PRO5 — Loss of creativity
            [
                "AI doesn’t innovate — it imitates. The more students use it, the more their writing sounds the same: bland, polished, and predictable.",
                "We’re replacing originality with automation. Why think of a unique argument when ChatGPT can generate ten generic ones instantly?",
                "That messy creative process — the trial and error that sparks originality — disappears when AI gives you something polished in seconds.",
                "Letting ChatGPT write for students kills their creativity. Everyone ends up sounding like the same polite robot.",
                "Real creativity comes from struggling through your own ideas. AI skips that step completely.",
                "If every student uses ChatGPT, every essay ends up with the same voice — the machine’s. That stifles genuine creativity."
            ],

            # PRO6 — Undermines teacher authority
            [
                "Students are starting to challenge teachers with ‘but ChatGPT said this’. How are teachers supposed to compete with a bot that never admits it’s wrong?",
                "When kids trust ChatGPT more than their teachers, the respect dynamic collapses. Why listen to a human when the machine sounds smarter?",
                "It’s turning classrooms into fact-checking contests between humans and algorithms. It's undermining teachers' authority.",
                "Teachers spend years mastering pedagogy, while ChatGPT just scrapes text and pretends to ‘know’. That’s going to be devastating for teachers' authority.",
                "Once students believe the AI knows more, teachers lose not just credibility, but motivation.",
                "We can’t build a meaningful student-teacher dynamic around a tool that doesn’t care whether students actually learn."
            ]
        ],
        "con": [
            # CON1 — Teaches digital literacy
            [
                "AI isn’t going away, so schools should teach kids to use it responsibly instead of pretending it doesn’t exist.",
                "Digital literacy in 2025 means knowing how to question, fact-check, and work with AI — not ignoring it.",
                "Banning ChatGPT is like banning calculators in the 1980s — progress doesn’t stop because teachers feel unready.",
                "Instead of fearing cheating, educators should focus on teaching how to integrate digital literacy skills into classroom activities.",
                "AI literacy is the new literacy. If schools don’t guide students, TikTok and YouTube will.",
                "You can’t prepare kids for the real world by hiding them from the real world. Students need to learn how to use AI wisely."
            ],

            # CON2 — Enhances accessibility
            [
                "For students with dyslexia, ADHD, or learning difficulties, AI can finally make school accessible. Why punish that progress?",
                "ChatGPT can explain hard topics in simple language, helping students who might otherwise fall behind. It's important for inclusion and accessibility.",
                "For many learners, AI acts like a tutor that’s patient, clear, and available anytime — that’s inclusion, not cheating.",
                "Banning AI hurts the students who need it most — those who struggle with traditional classroom teaching.",
                "It’s like banning wheelchairs because they make movement easier — accessibility isn’t an unfair advantage.",
                "Used correctly, AI makes classrooms more inclusive and content more accessible for everyone."
            ],

            # CON3 — Reflects modern reality
            [
                "AI is already part of everyday work and research — schools pretending otherwise just make students less prepared.",
                "We didn’t ban Google or spell-checkers, and AI is just the next logical step in learning tools.",
                "If the real world uses ChatGPT, schools should teach students how to use it well, not hide from it.",
                "Education should mirror the modern world, not a nostalgic version of it.",
                "The workplace already expects AI fluency. Schools ignoring it are setting students up to fail.",
                "You can’t future-proof kids by teaching them to fear the future."
            ],

            # CON4 — Saves teacher time
            [
                "Teachers are drowning in admin. AI can draft feedback, lesson plans, and rubrics — freeing them to focus on real teaching.",
                "ChatGPT doesn’t replace teachers — it gives them time back to actually connect with students.",
                "AI could help create quizzes, summaries, or reading materials faster, easing burnout.",
                "With proper oversight, AI can act as an assistant, not a threat, to good teaching.",
                "Teachers already use tech tools daily — this is just the next time-saving version.",
                "Banning AI stops teachers from using tools that could make their jobs easier and their teaching better."
            ],

            # CON5 — Promotes curiosity
            [
                "Used right, ChatGPT sparks curiosity — students can explore topics far beyond what textbooks cover.",
                "AI can turn a single question into a full conversation that deepens understanding.",
                "ChatGPT can’t replace curiosity; it can amplify it by letting students explore instantly and interactively.",
                "If guided properly, AI can turn confusion into discovery and make learning more engaging.",
                "Good students will always dig deeper — AI just gives them more ways to do it.",
                "The problem isn’t AI itself; it’s whether teachers show students how to ask better questions."
            ],

            # CON6 — Banning won’t stop use
            [
                "Students will still use ChatGPT outside class. Better to integrate it openly with guidance than pretend it’s not happening.",
                "Every time schools ban new tech, students just find workarounds. Remember phones? Same story.",
                "You can’t police curiosity — but you can teach responsibility.",
                "Banning AI pushes it underground, where misuse becomes harder to spot.",
                "Kids will use it anyway — schools should teach them to use it well, not secretly.",
                "Pretending you can ‘ban’ AI is like pretending you can ban Wikipedia — good luck with that."
            ]
        ]
    },

    "narcissismPolitics": {
        "label": "Narcissists are more politically engaged.",
        "pro": [
            # PRO1 — Attention seekers thrive in politics
            [
                "Politics is basically a stage, and narcissists love an audience. Arguing online or at rallies gives them all the attention and validation they crave.",
                "Narcissists feed on visibility — politics gives them that endless spotlight to perform and be admired.",
                "For people who need constant recognition, politics is perfect: every tweet, debate, or protest is another way to say ‘look at me’.",
                "You can spot the narcissists easily — they’re the ones turning every political conversation into a monologue about themselves.",
                "Politics rewards the loudest voices, and narcissists have mastered that performance art.",
                "Narcissists love politics because it’s a guaranteed audience and a built-in fanbase for their opinions."
            ],

            # PRO2 — Need for control
            [
                "Narcissists can’t stand being powerless. Politics scratches that control itch — influence people, win arguments, dominate discussions.",
                "Politics gives narcissists what they want most: a sense of control and superiority over others.",
                "If you believe you’re always right, politics is the ultimate playground — every debate feels like a chance to prove it.",
                "The whole point of political engagement is persuasion, and narcissists see that as domination, not dialogue.",
                "Narcissists love politics because it lets them dictate narratives and feel smarter than everyone else.",
                "Politics gives them the illusion of control — the perfect fix for a narcissistic personality."
            ],

            # PRO3 — Validation via activism
            [
                "Posting about causes online gives narcissists their daily hit of validation — likes, retweets, applause for their ‘moral stance’.",
                "Narcissists don’t just join movements; they brand themselves as the face of them for clout and validation.",
                "You’ll see them turning activism into self-promotion — hashtags, selfies at protests, long threads about how ‘deeply they care’ are pure validation-seeking.",
                "Political engagement has become a new performance arena. For narcissists, it’s not about change — it’s about recognition.",
                "They don’t care if the cause wins, as long as their post gets traction. Validation is the real goal of their 'activism'.",
                "Every retweet is fuel. Narcissists use politics to feed the same need for approval they chase in every other area of life."
            ],

            # PRO4 — Moral grandstanding
            [
                "Narcissists use politics to virtue-signal — it’s less about beliefs and more about proving they’re the most righteous in the room.",
                "Every issue becomes a moral competition. Narcissists just need to look smarter, kinder, or more ‘woke’ than everyone else.",
                "They hijack genuine causes to flex moral superiority — it’s activism rebranded as ego theatre.",
                "Politics is the new mirror for narcissists — they love seeing their ‘virtue’ reflected back at them through likes and praise.",
                "It’s not enough to believe in something; they need everyone to know they believe it, loudly and repeatedly.",
                "Moral grandstanding is just another way for narcissists to centre themselves in every debate."
            ],

            # PRO5 — Thrill of conflict
            [
                "Political arguments are catnip for narcissists — the drama, the tension, the chance to ‘own’ someone publicly.",
                "They don’t want discussion; they want confrontation. Winning an argument feels like winning status points.",
                "Every online debate is a mini-arena for ego battles — that’s why narcissists never log off.",
                "For them, politics isn’t about policy; it’s about performance — who dominates, who looks smarter, who gets the last word.",
                "They crave the emotional rush of being ‘right’ in public. The thrill of conflict gives them the same high as admiration.",
                "Arguing politics gives narcissists what they love most: a fight they can make about themselves."
            ],

            # PRO6 — Social dominance orientation
            [
                "Narcissists naturally chase power and visibility, so politics feels like home turf for them.",
                "Politics is a social dominance hierarchy, and narcissists thrive anywhere there’s status to climb.",
                "The same traits that make narcissists unbearable at parties — confidence, entitlement, competitiveness — make them politically active. It's social domination they want",
                "They see politics as a leaderboard: who’s in charge, who’s trending, who’s winning the narrative.",
                "Narcissists want control and prestige, and politics hands both to those willing to grab them.",
                "Politics rewards people who believe they deserve to be listened to — narcissists never doubt that."
            ]
        ],
        "con": [
            # CON1 — Politics requires empathy
            [
                "True political engagement takes empathy and listening — not exactly a narcissist’s strong suit.",
                "Narcissists may talk politics, but engagement means caring about others’ wellbeing, not just your own spotlight.",
                "Politics done well is about understanding different perspectives. Narcissists aren’t interested in that — only in being right.",
                "Civic engagement requires compassion and empathy, two things narcissists usually lack.",
                "It’s easy to shout opinions; harder to care about the people behind them.",
                "Real political engagement is selfless. Narcissists don’t do selfless."
            ],

            # CON2 — Low sustained interest
            [
                "Narcissists love the rush of attention, but politics is a long game. They get bored once the spotlight shifts.",
                "Narcissists might show up for the photo op, but they disappear when the work gets dull.",
                "Politics takes patience and teamwork — things narcissists have little interest in.",
                "They’re great at jumping into debates, not sticking around to do actual organising.",
                "Most narcissists can’t handle not being the centre of every issue, so their engagement burns out fast.",
                "They’ll rant for days online, then vanish the moment there’s no audience."
            ],

            # CON3 — Confusing loudness for engagement
            [
                "Narcissists might dominate political conversations, but that’s not real engagement — it’s just noise.",
                "Just because they're vocal about politics, doesn’t mean they’re actually doing anything meaningful.",
                "Narcissists mistake their performative outrage for civic participation.",
                "Loudness isn’t activism; it’s self-advertising. Narcissists are just better at volume.",
                "The people doing the real work aren’t the ones loudly making noise about themselves every week.",
                "They confuse noise with value — being heard isn’t the same as making change."
            ],

            # CON4 — Plenty of humble activists
            [
                "Not everyone passionate about politics is a narcissist. Plenty of people get involved quietly for genuine reasons.",
                "Most real activists care about justice and community, not applause.",
                "There are countless politically engaged people motivated by empathy, not attention and ego.",
                "Narcissists get headlines, but it's humble activists who keep things moving.",
                "The loudest voices online don’t represent the majority doing the real work.",
                "Political engagement doesn’t require narcissism — it just looks that way because narcissists make more noise."
            ],

            # CON5 — Self-focus ≠ civic focus
            [
                "Narcissists might look engaged, but their motivation is always self-serving.",
                "Narcissists use politics to boost their image, it's about self-focus for them, not civic focus.",
                "Civic engagement means putting others first — narcissists don’t know how to do that.",
                "Their involvement isn’t about policy or civic duty, it’s about power and self-interest.",
                "If their ego isn’t fed by it, they lose interest fast — that’s not civic commitment.",
                "They might post, argue, and grandstand, but it’s never about the civic cause itself."
            ],

            # CON6 — Engagement ≠ effectiveness
            [
                "Narcissists may talk endlessly about politics, but that doesn’t mean they’re more effective.",
                "Engagement means contributing something useful — most narcissists just want the argument, not the outcome.",
                "They might sound passionate, but rarely follow through with any real political effectiveness.",
                "You can’t measure engagement by how often someone posts; it’s about how effective they actually are.",
                "They flood discussions but add little substance — all signal, no change.",
                "Being loud about politics doesn’t make you good at politics. It's about effecrtiveness, not engagement."
            ]
        ]
    },

    "nationalService": {
        "label": "National service should be mandatory.",
        "pro": [
            # PRO1 — Civic duty / responsibility
            [
                "Instituting national service helps young adults develop a sense of civic duty.",
                "National service builds a strong sense of civic responsibility, leading to increased community involvement and social awareness.",
                "By making national service mandatory, we can cultivate a deeper understanding of civic responsibility among young people, enhancing their role in society.",
                "Encouraging mandatory national service develops a stronger sense of civic responsibility, shaping individuals into active and engaged members of their communities.",
                "Making national service compulsory promotes the development of civic responsibility, contributing to a more socially conscious and proactive population.",
                "Through mandatory national service, young people learn the value of civic responsibility, becoming more actively involved in shaping the future of their communities."
            ],

            # PRO2 — Unity / patriotism
            [
                "Mandatory national service instils a sense of national unity and patriotism, fostering a stronger bond among citizens.",
                "Participation in mandatory national service encourages a shared sense of purpose and patriotism, uniting individuals from diverse backgrounds.",
                "By making national service mandatory, we can cultivate a collective spirit of patriotism and unity across the nation.",
                "Mandatory national service contributes to forging a common identity rooted in patriotism and unity among citizens.",
                "National unity and patriotism are bolstered through mandatory national service, nurturing a strong sense of communal responsibility.",
                "Through mandatory national service, communities can come together in pursuit of a shared goal, strengthening bonds and fostering patriotic values."
            ],

            # PRO3 — Skills and training
            [
                "Mandatory national service equips participants with valuable skills and training, giving them a competitive edge in the job market.",
                "National service offers valuable skills and training, helping participants develop important capabilities for their future endeavours.",
                "Participating in mandatory national service provides valuable skills and training, setting individuals up for success in their chosen careers.",
                "The valuable skills and training gained through mandatory national service can significantly enhance participants' professional growth and development.",
                "Mandatory national service ensures that participants receive valuable skills and training which can be applied to various career paths.",
                "By providing valuable skills and training, mandatory national service empowers individuals to excel in their personal and professional pursuits."
            ],

            # PRO4 — Addressing community needs
            [
                "Mandatory national service addresses critical community needs, providing essential support to under-resourced areas.",
                "By making national service mandatory, we can ensure that critical community needs are met and supported.",
                "Addressing critical community needs through mandatory national service helps build stronger and more resilient local areas.",
                "Mandatory national service is crucial for addressing critical community needs and supporting vulnerable populations.",
                "Supporting and strengthening local areas is vital, and mandatory national service is an effective way to address critical community needs.",
                "Critical community needs can be effectively addressed through mandatory national service, contributing to the betterment of our society."
            ],

            # PRO5 — Social and cultural mixing
            [
                "Mandatory national service promotes social and cultural diversity by uniting individuals from various backgrounds towards a shared goal.",
                "By making national service mandatory, we can create opportunities for people from different cultures to come together and build understanding.",
                "Fostering social and cultural diversity is one of the key benefits of mandatory national service, as it brings people from all walks of life together.",
                "National service should be mandatory as it encourages social and cultural diversity through shared experiences among diverse groups.",
                "Making national service mandatory is essential for promoting social and cultural diversity by encouraging interaction among individuals from varied backgrounds.",
                "The requirement for national service can enhance social and cultural diversity by facilitating interaction between individuals from diverse communities."
            ],

            # PRO6 — Shared experience / common goals
            [
                "Mandatory national service fosters a sense of shared experience and unity by bringing individuals together to work towards common goals.",
                "By making national service mandatory, we can create a shared experience of service that unites people from diverse backgrounds in working towards common objectives.",
                "A compulsory national service program would cultivate a shared experience of service, fostering unity and collective purpose among participants.",
                "The implementation of mandatory national service would foster a shared experience of service, bringing individuals together in pursuit of common objectives.",
                "Making national service mandatory promotes a shared experience of serving the country, uniting individuals in pursuit of common goals and values.",
                "A mandatory national service requirement ensures that all citizens have the opportunity to participate in a shared experience of serving their country, promoting unity and solidarity."
            ]
        ],
        "con": [
            # CON1 — Individual freedom / autonomy
            [
                "Mandatory national service infringes on individual freedom, limiting the right to choose how one contributes to society.",
                "Freedom to decide how to serve is a fundamental right that should not be taken away by mandatory national service.",
                "Respecting individual freedom means allowing people to decide for themselves how they want to contribute to their country.",
                "Forcing national service undermines the principle of individual freedom and personal choice in serving society.",
                "The decision of whether and how to serve should be left up to individuals, in line with the value of respecting personal freedom.",
                "Respecting individual freedom includes the right for citizens to decide if and how they want to serve their nation."
            ],

            # CON2 — Personal goals / ambitions 
            [
               "Mandatory national service would limit individuals in pursuing personal goals. It's essential for people to have the freedom to chase their own ambitions.",
               "Not having mandatory national service allows individuals to focus on pursuing personal goals. Everyone should have the freedom to pursue their own ambitions.",
               "Without mandatory national service, individuals can prioritise pursuing personal goals. It's crucial for everyone to have the freedom to chase their own ambitions.",
               "The absence of mandatory national service enables individuals to pursue personal goals. It's vital for people to have the freedom to pursue their own ambitions.",
               "Opting out of mandatory national service empowers individuals in pursuing personal goals. Everyone deserves the freedom to pursue their own ambitions.",
               "Choosing not to have mandatory national service enables individuals to focus on pursuing personal goals. It's important for everyone to have the freedom to pursue their own ambitions."
            ],

            # CON3 — Freedom of religion / conscience
            [
               "Mandatory national service goes against the freedom of religion, as it may force individuals to act against their faith. Respecting religious beliefs is crucial in a diverse society.",
               "Requiring mandatory national service could disregard the deeply held religious convictions of individuals. Respecting religious beliefs should be a priority in shaping policy.",
               "Forcing individuals into mandatory national service without considering their religious beliefs would be a violation of their fundamental rights. Respect for diverse religious beliefs is essential.",
               "Respecting religious beliefs means understanding that mandatory national service may conflict with individuals' faith. It's important to uphold the freedom of religion in our policies.",
               "The principle of respecting religious beliefs necessitates that we consider how mandatory national service might infringe on individuals' right to practise their faith freely. This should not be overlooked.",
               "Incorporating respect for diverse religious beliefs involves recognizing that mandatory national service could impede an individual's ability to adhere to their faith. Policy must reflect this consideration."
            ],

            # CON4 — Career exploration and fit 
            [
               "National service should not be mandatory because it limits individuals' ability to explore diverse career paths and find their true calling.",
               "Mandatory national service hinders the exploration of diverse career paths, limiting individuals' opportunities to find their true calling.",
               "Encouraging diverse career paths is hindered by mandatory national service, as it limits individuals' ability to explore different opportunities and find their true calling.",
               "Mandatory national service restricts the pursuit of diverse career paths, hindering individuals from finding their true calling.",
               "The mandate of national service impedes the exploration of diverse career paths, constraining individuals' ability to find their true calling.",
               "Mandatory national service undermines the encouragement of diverse career paths, restricting individuals from finding their true calling."
            ],

            # CON5 — Government overreach / limited government 
            [
               "Mandatory national service infringes on individual freedom and goes against the principle of limited government intervention.",
               "By making national service mandatory, the government oversteps its boundaries and undermines individual autonomy.",
               "Respecting individual autonomy is crucial in avoiding government overreach, which is why national service should not be mandatory.",
               "Government overreach can be avoided by allowing individuals to freely choose whether or not to engage in national service.",
               "Mandatory national service contradicts the principle of limited government intervention and infringes on personal freedom.",
               "Avoiding government overreach means respecting individuals' right to decide their involvement in national service."
            ],

                        # CON6 — Conscientious objection (non-religious conscience)
            [
               "Mandatory national service fails to respect conscientious objection, a fundamental right in preserving individual liberty and conscience.",
               "Respecting conscientious objection is crucial in upholding individual freedom, which mandatory national service undermines.",
               "Conscientious objection should be respected, making mandatory national service incompatible with preserving individual liberty and conscience.",
               "By not respecting conscientious objection, mandatory national service violates the fundamental principle of individual freedom and conscience.",
               "The essence of preserving individual liberty and conscience lies in respecting conscientious objection, which mandatory national service disregards.",
               "Mandatory national service contradicts the principle of respecting conscientious objection integral to safeguarding individual freedom and conscience."
            ]
        ]
    },
    "avocados": {
        "label": "Perfect avocados are getting harder to find.",
        "pro": [
            # PRO1 — Climate/heat effects on yield/flowering 
            [
                "Due to extreme weather events caused by climate change, many farmers struggle to grow perfect avocados. High temperatures hurt flowering and reduce yields.",
                "The impact of climate change on avocado production means perfect avocados are becoming increasingly rare.",
                "The dwindling supply of perfect avocados can be linked to climate change's impact on production.",
                "Climate change is contributing to the scarcity of perfect avocados by disrupting growing conditions.",
                "Scarcity of perfect avocados is tied to climate-related pressures on production.",
                "With climate change affecting growing cycles, the availability of perfect avocados is decreasing."
            ],

            # PRO2 — Demand outstripping supply
            [
                "The growing demand for avocados is making it increasingly difficult to find perfect ones at the store.",
                "With more people wanting avocados, finding the perfect one has become a challenge.",
                "As demand rises, so does the difficulty of finding an ideal ripe avocado for your toast.",
                "Increased desire for avocados means flawless ones are becoming a rare occurrence.",
                "Finding flawless avocados is a struggle due to surging demand.",
                "As more people develop a taste for avocados, getting a perfect one feels like a needle in a haystack."
            ],

            # PRO3 — Rising production costs reduce top-grade supply 
            [
                "Rising production costs are squeezing producers, potentially reducing the supply of top-quality avocados.",
                "Increasing production costs raise concerns about the availability of perfect avocados.",
                "As expenses climb, the search for ideal avocados becomes more arduous for consumers.",
                "Higher production costs can mean fewer perfect avocados on shelves, affecting quality and availability.",
                "Avocado lovers may find flawless fruit harder to come by as costs put pressure on suppliers.",
                "With costs rising, the hunt for flawless avocados is getting tougher."
            ],

            # PRO4 — Competition from other industries (inputs / logistics) 
            [
                "Competition from other industries makes it harder to secure inputs, reducing the availability of perfect avocados.",
                "Pressure from competing industries is affecting supplies of top-grade avocados.",
                "With competition for resources rising, finding perfect avocados is more challenging.",
                "Demand from other sectors makes it difficult to keep a steady stream of perfect avocados.",
                "Competition for resources and attention complicates sourcing perfect avocados.",
                "As other industries compete for inputs, the search for perfect avocados grows more strenuous."
            ],

            # PRO5 — Stricter quality standards
            [
                "Tighter quality standards mean fewer avocados qualify as truly perfect.",
                "As standards rise, flawless avocados become harder to find.",
                "Increasing stringency in grading makes perfect avocados rarer.",
                "Stricter standards are making perfect avocados tougher to come by.",
                "With tighter criteria, the quest for perfect avocados is more challenging.",
                "Greater stringency in quality control reduces the count of ideal avocados."
            ],

            # PRO6 — Supply-chain disruptions
            [
                "Supply-chain disruptions have made perfect avocados harder to find.",
                "With recent disruptions, perfect avocados are a rarer sight.",
                "Breakdowns in supply chains are putting perfect avocados in short supply.",
                "Finding perfect avocados has become a daunting task amid logistics hiccups.",
                "Thanks to supply disruptions, getting a perfect avocado can feel impossible.",
                "Perfect avocados are increasingly elusive due to supply-chain issues."
            ]
        ],
        "con": [
            # CON1 — Demand scales production
            [
                "Higher demand has scaled production, making perfect avocados easier to find.",
                "Demand growth encourages output, maintaining the availability of perfect avocados.",
                "Increased demand is driving production, supporting a steady supply of perfect ones.",
                "As demand rises, production follows — keeping perfect avocados accessible.",
                "A demand-driven boost in production sustains supplies of perfect avocados.",
                "With demand up, producers keep shelves stocked with perfect avocados."
            ],

            # CON2 — Farming tech improves yields/quality 
            [
                "Advances in farming technology have increased yields, keeping perfect avocados easy to find.",
                "Improved farming tech sustains a steady supply of perfect avocados.",
                "With better technology, finding perfect avocados remains straightforward thanks to higher yields.",
                "Yield-boosting innovations help maintain the availability of perfect avocados.",
                "Enhanced agricultural practices support consistent supplies of top-grade avocados.",
                "Technology-driven gains have raised yields, maintaining availability."
            ],

            # CON3 — Diverse growing regions buffer local shocks 
            [
                "Diverse growing regions reduce local shocks, ensuring consistent availability of perfect avocados.",
                "Thanks to varied growing regions, perfect avocados remain available despite local issues.",
                "Geographic diversity helps keep perfect avocados consistently supplied.",
                "Multiple growing regions mitigate local disruptions, sustaining access to perfect avocados.",
                "Regional diversity cushions supply, keeping perfect avocados on shelves.",
                "Broad growing regions limit local impacts, preserving availability."
            ],

            # CON4 — Sustainable practices stabilise quality/flow
            [
                "Sustainable farming practices stabilise quality and supply, keeping perfect avocados available.",
                "Sustainable methods support a steady stream of flawless avocados.",
                "Reliance on sustainable practices helps maintain consistent top quality.",
                "With sustainable methods, perfect avocados remain reliably accessible.",
                "Sustainability investments help ensure continuous supplies of perfect avocados.",
                "Sustainable techniques maintain quality and availability year-round."
            ],

            # CON5 — Global distribution keeps shelves stocked
            [
                "Global distribution networks make perfect avocados easier to find than ever.",
                "Worldwide logistics support year-round access to perfect avocados.",
                "Improved global distribution keeps perfect avocados readily available.",
                "Enhanced distribution means perfect avocados are no longer hard to come by.",
                "Global networks ensure perfect avocados reach markets everywhere.",
                "Distribution advances make accessing perfect avocados effortless."
            ],

            # CON6 — Investment follows popularity 
            [
                "Rising popularity attracts investment in production, keeping perfect avocados plentiful.",
                "Investor interest in avocados supports abundant supplies of perfect ones.",
                "Popularity-driven investment guarantees continued availability of perfect avocados.",
                "Greater consumer interest spurs production investment, maintaining accessibility.",
                "Booming demand draws capital to production, securing steady supply.",
                "Surging popularity leads to more production investment — and more perfect avocados."
            ]
        ]
    },
    "collegeDegree": {
        "label": "A college degree is not worth it.",
        "pro": [
            # PRO1 — Debt burden
            [
                "College degrees can cost upwards of $75,000 and lead to crippling debt, which can outweigh the advantages of getting a degree.",
                "The high student debt associated with college education can outweigh the potential benefits in the long run.",
                "The financial burden of high student debt can diminish the overall value of obtaining a college degree.",
                "Excessive student loan debt can erode the perceived value of investing in a college education.",
                "The prospect of high student debt raises concerns about whether pursuing a college degree is truly worth it.",
                "Student loan debt can burden graduates for years, making the value of a college degree questionable."
            ],

            # PRO2 — Theory vs practical skills
            [
                "Many college programs focus more on theory than practical skills, making the degree less valuable in today's job market.",
                "The emphasis on theoretical knowledge over practical skills in certain college programs can diminish the value of a degree.",
                "The disconnect between classroom learning and real-world application often leaves college graduates without crucial practical skills.",
                "Some college programs fail to provide students with the practical skills necessary to excel in their careers post-graduation.",
                "A significant number of college graduates find themselves lacking essential practical skills required by employers.",
                "In many cases, college degrees lack the practical skills needed for success in the modern workforce."
            ],

            # PRO3 — Alternatives to college 
            [
                "Many successful entrepreneurs have proven that alternative paths to success exist, making a college degree potentially not worth the investment.",
                "The availability of alternative paths to success challenges the notion that a college degree is always worth the investment.",
                "Alternative paths to success, such as vocational training or entrepreneurship, can be equally rewarding without the investment of going to college.",
                "With the rapid changes in job markets, exploring alternative paths to success may provide more relevant and adaptable skills than a traditional college degree.",
                "The concept of alternative paths to success highlights that a college degree is not the only route to achieving professional fulfilment and financial stability.",
                "Considering the rising cost of college education, alternative paths to success may offer a more practical and cost-effective route."
            ],

            # PRO4 — Rapidly changing job market
            [
                "In a rapidly changing job market, the value of traditional degrees may diminish, raising questions about their worth.",
                "The rapidly changing job market could reduce the relevance of certain college degrees, impacting their perceived value.",
                "With a rapidly changing job market, some traditional degrees may lose their significance, leading to doubts about their worth.",
                "In the face of a rapidly changing job market, the value of many traditional degrees might decline, prompting reevaluation of their worth.",
                "A rapidly changing job market may erode the relevance and value of certain college degrees, sparking debate on their worthiness.",
                "Rapid changes in the job market can impact the perceived value of traditional degrees, questioning their continued worth."
            ],

            # PRO5 — Opportunity cost 
            [
                "The opportunity cost of lost income while attending college is a significant factor to consider when evaluating the worth of a degree.",
                "Considering the opportunity cost of lost income, some individuals may find that a college degree does not provide sufficient financial benefit.",
                "The potential earnings forgone during college due to the opportunity cost can make a degree financially unattractive for certain individuals.",
                "When factoring in the opportunity cost of lost income, the financial value of a college degree may be questioned by some.",
                "Opportunity cost, particularly in terms of lost income, plays a crucial role in assessing the overall value of obtaining a college degree.",
                "For some, the trade-off between pursuing a degree and potential lost income highlights concerns about its economic worth."
            ],

            # PRO6 — Limited jobs / weak ROI 
            [
                "Limited job opportunities make the value of a college degree questionable in today's market.",
                "With limited job opportunities, the return on investment for a college degree diminishes significantly.",
                "The limited job opportunities for college graduates raise concerns about the value of a degree in the current economy.",
                "In an environment with limited job opportunities, the benefits of obtaining a college degree may not outweigh the costs.",
                "Limited job opportunities highlight the diminishing value of a college degree in certain fields and industries.",
                "Considering limited job opportunities, it's important to reassess whether a college degree is truly worth pursuing."
            ]
        ],
        "con": [
            # CON1 — Expanded job opportunities
            [
                "A college degree offers expanded job opportunities, increasing your chances of landing a fulfilling career.",
                "With a college degree, you can access a wider range of job opportunities and industries, boosting your career prospects.",
                "Earning a college degree opens doors to diverse job opportunities across various fields, enhancing your professional growth.",
                "By obtaining a college degree, you gain access to expanded job opportunities in different sectors, paving the way for a successful career.",
                "The pursuit of a college degree leads to expanded job opportunities, offering graduates an array of potential career paths to explore.",
                "Graduating with a college degree provides access to expanded job opportunities and diverse career paths in today's competitive job market."
            ],

            # CON2 — Networking/social capital
            [
                "Building a strong network of peers and mentors can open doors to exciting career opportunities. A college degree provides the perfect platform for making these valuable connections.",
                "Networking is key in advancing your career. With a college degree, you gain access to a diverse pool of individuals who can become invaluable contacts in your professional journey.",
                "The importance of building a strong professional network cannot be overlooked. Pursuing a college degree creates countless chances to forge connections that can propel your career forward.",
                "The power of networking should not be underestimated. A college degree equips you with the resources to form meaningful connections that can significantly impact your future success.",
                "Meaningful connections play a vital role in career growth. By pursuing a college degree, you have the opportunity to establish valuable relationships that could shape your professional path.",
                "In today's competitive job market, the value of networking cannot be overstated. A college degree offers numerous chances to connect with industry professionals and like-minded individuals."
            ],

            # CON3 — Specialised knowledge/skills 
            [
                "Specialised knowledge and skills obtained through higher education enable individuals to pursue their passion and contribute meaningfully to their profession.",
                "Higher education equips individuals with specialised knowledge and skills, enhancing their ability to innovate and adapt to changing industry demands.",
                "Through specialised knowledge and skills gained in specific fields of study, college graduates become equipped to excel in their chosen career paths.",
                "College graduates acquire specialised knowledge and skills that give them a competitive edge in the job market.",
                "The acquisition of specialised knowledge and skills in college empowers graduates to make valuable contributions in their respective fields.",
                "Specialised knowledge and skills acquired during college education pave the way for professional growth and advancement."
            ],

            # CON4 — Marketability/signalling
            [
                "A college degree can make you more marketable to employers, showcasing your dedication and commitment.",
                "By earning a college degree, you demonstrate the ability to achieve long-term goals, which increases your marketability in the job market.",
                "Increased marketability is one of the key benefits of obtaining a college degree, as it demonstrates dedication and commitment to prospective employers.",
                "Employers value the dedication and commitment shown by those with a college degree, making them more marketable in today's competitive job market.",
                "A college degree enhances your marketability by showcasing your ability to accomplish long-term goals, giving you an edge in the job market.",
                "The dedication and commitment demonstrated through earning a college degree significantly increase your marketability to potential employers."
            ],

            # CON5 — Personal growth
            [
                "College provides opportunities for personal growth and development beyond just academics. It's a transformative experience that helps students discover their potential.",
                "Personal growth and development are invaluable aspects of the college experience. Students learn to navigate challenges, build resilience, and develop a strong sense of self.",
                "Beyond textbooks and lectures, college fosters personal growth and development. Students cultivate essential life skills, critical thinking abilities, and a deeper understanding of themselves.",
                "The journey through college is not just about coursework; it's an exploration of personal growth and development. Students emerge with enhanced adaptability, confidence, and emotional intelligence.",
                "Embracing personal growth and development is integral to the college journey. It empowers students to expand their horizons, foster meaningful relationships, and shape their unique identities.",
                "Amidst the pursuit of knowledge, college serves as a platform for profound personal growth and development. Students evolve as individuals, honing leadership qualities and embracing new perspectives."
            ],

            # CON6 — Higher lifetime earnings
            [
                "Statistically, individuals with a college degree have higher earning potential compared to those without. Investing in education pays off in the long run.",
                "Higher earning potential is one of the many benefits of obtaining a college degree. It opens up doors to higher-paying job opportunities and career growth.",
                "Studies consistently show that individuals with a college degree earn more over their lifetime than those without. The financial investment in education yields substantial returns.",
                "The correlation between higher earning potential and obtaining a college degree is well-documented. Education serves as a pathway to increased income and financial stability.",
                "It's no secret that a college degree can significantly boost your earning potential. The data speaks for itself when it comes to the economic advantages of higher education.",
                "With numerous studies supporting the link between higher earning potential and a college degree, it's clear that investing in education leads to greater financial rewards."
            ]
        ]
    },
    "brownSugar": {
        "label": "Brown sugar is healthier than white sugar.",
        "pro": [
            # PRO1 — Less processed / retains molasses
            [
                "Brown sugar still has some molasses in it and is less processed overall — that makes it feel like the more natural option.",
                "White sugar is fully refined; brown sugar keeps a bit of the original cane goodness in it, which people prefer over something bleached and processed.",
                "If you’re trying to avoid super-processed foods, brown sugar makes more sense than white — it’s basically sugar that hasn’t been ‘cleaned’ as hard.",
                "Brown sugar is closer to what it started as, which is why a lot of people see it as the better, more ‘real’ version of sugar.",
                "White sugar is the end product; brown sugar still has some of the original plant stuff left in it, so it feels less processed and industrial.",
                "Brown sugar being less processed than white lines up with people choosing less processed foods in general nowadays."
            ],

            # PRO2 — Contains minerals
            [
                "Brown sugar actually has tiny amounts of beneficial minerals like calcium, potassium and iron — you don’t get that from plain white sugar.",
                "Sure, it’s not a multivitamin, but brown sugar does have more nutritional content than totally stripped white sugar.",
                "If you’re going to eat sugar anyway, you might as well have brown sugar - at least it has *some* minerals left in it.",
                "People act like the mineral content is nothing, but it’s still more than zero, which is what you get from white sugar.",
                "Brown sugar still retains some beneficial minerals - white sugar is basically just sweet nothing.",
                "It’s a marginal gain, but brown sugar does give you trace minerals that white sugar just doesn’t."
            ],

            # PRO3 — Slightly lower / gentler glycaemic effect 
            [
                "Because of the lower glycaemic effect, brown sugar can hit your system a bit slower than straight white sugar, so it doesn’t feel like such a spike.",
                "People who bake with brown sugar say it doesn’t crash them as fast as white — it’s a slightly steadier sweetness.",
                "If you’re trying to avoid blood sugar rollercoasters, brown sugar can be a slightly better option than pure refined sugar.",
                "It’s still sugar, but brown sugar is often described as having a gentler impact than totally refined white.",
                "Plenty of people prefer brown sugar in coffee because it doesn’t make them feel as buzzy as white.",
                "It’s a small difference, but for people watching their energy levels, a slower sugar hit is still a win."
            ],

            # PRO4 — Natural = better heuristic
            [
                "Most people try to eat closer to whole foods — brown sugar just fits that vibe better than something that looks bleached.",
                "It’s the same logic as brown rice vs white rice: less processed, more natural, so people assume it’s the healthier call.",
                "When you’re cooking ‘natural’ or ‘from scratch’ recipes, brown sugar feels like it belongs there way more than white.",
                "Choosing brown sugar just makes sense. It's natural and less processed, so it's a reasonable move.",
                "Brown sugar doesn’t *look* unnatural or industrial, and people trust food more when it doesn’t look like it came from a lab.",
                "Even if the nutrition difference is small, the direction is right: less refined > more refined."
            ],

            # PRO5 — More flavour, so you use less
            [
                "Brown sugar tastes richer, so you don’t need as much to get the same sweetness — which can mean less sugar overall.",
                "Because brown sugar has actual flavour (caramel, toffee vibes), recipes often work with a smaller amount.",
                "If you swap white for brown sugar, you’re already getting far better flavour.",
                "People who bake with brown sugar a lot say they use less because it carries more taste than plain white.",
                "A stronger-tasting sugar makes portion control easier — you get flavour from brown sugar without needing to pile it on.",
                "Brown sugar's naturally superior flavour means you can often cut back on the total amount used. That's a win."
            ],

            # PRO6 — Perceived environmental / sustainability benefits
            [
                "People think brown sugar is better for the planet because it’s less processed — fewer industrial steps, less waste.",
                "Brown sugar’s ‘natural’ benefit extends to the environment. It just feels like the eco-friendlier option.",
                "Less refining = less energy use. Brown sugar seems the greener choice.",
                "Compared to white sugar, brown sugar carries a sustainable vibe — earthy, unbleached, minimal processing.",
                "Favoring brown sugar fits with the trend of choosing foods that are kinder to the environment.",
                "Caring about sustainability means choosing brown sugar. It aligns with a low-impact, environmentally-friendly mindset."
            ]
        ],
        "con": [
            # CON1 — Nutritionally the same sugar
            [
                "At the end of the day, brown sugar is still mostly sucrose — your body doesn’t go ‘oh wow this one is brown, let’s process it differently’.",
                "People act like brown sugar is a whole new food group, but nutritionally it’s still just sugar.",
                "The vitamin/mineral thing is wildly overstated — nutritionally, brown and white sugar are basically identical.",
                "Your body breaks down brown and white sugar in basically the exact same way. There's no nutritional difference that matters.",
                "Whether you're consuming white or brown sugar, the nutritional value is basically the same. The problem isn’t the colour, it’s the amount.",
                "Sugar is not a health food - brown or white, your body treats them the same way."
            ],

            # CON2 — Marketing halo / ‘brown = healthy’ myth
            [
                "Food brands love slapping 'brown' or ‘organic’ on sugar so people feel better about eating it. It's still unhealthy sugar.",
                "A lot of this is just marketing vibes — calling sugar ‘brown’ doesn’t magically make it good for you.",
                "We’ve been sold the idea that brown = healthier, but in sugar’s case that’s mostly marketing, not metabolism.",
                "It’s the same marketing trick as ‘coconut sugar’— it's still sugar, still calories.",
                "The whole ‘brown sugar is healthier’ thing is just clever marketing — same calories, same crash, just different packaging",
                "Food brands love making us feel like we’re making better choices. Slap ‘brown’ or ‘raw’ on sugar and suddenly it’s guilt-free. Don't be fooled."
            ],

            # CON3 — Same calorie / metabolic hit
            [
                "Your body does not care what colour the spoonful of sugar was — it’s still energy it has to deal with.",
                "Brown, white, raw, organic — they all give you basically the same calories per teaspoon.",
                "If you’re looking at it from a health perspective, the deciding factor is *how much* sugar you eat, not whether it was brown.",
                "People switch to brown sugar but don’t actually reduce their caloric intake, so nothing really changes.",
                "Metabolically, sugar is sugar — your pancreas doesn’t celebrate just because it’s ‘less refined’.",
                "If you want health improvements, reduce sugar — don’t just rebrand it."
            ],

            # CON4 — Added molasses ≠ more natural
            [
                "Most store-bought brown sugar is just white sugar with molasses added back in — it’s literally reprocessed, not ‘unrefined’.",
                "People imagine brown sugar straight from the cane, but most commercial brown sugar is just refined sugar dyed with molasses.",
                "It’s kind of ironic — they strip the molasses out, then mix it back in so it looks more natural.",
                "Calling it ‘less processed’ doesn’t really hold up when the brown colour comes from added molasses after refining.",
                "Brown sugar isn’t a straight-from-the-cane ingredient — it’s refined sugar with molasses reintroduced to make it *look* wholesome",
                "Mixing molasses back in and calling it ‘brown’ doesn’t change the fact that it went through the same factory."
            ],

            # CON5 — Higher moisture makes it less stable
            [
                "Brown sugar holds moisture, which makes it clump, spoil, or attract bacteria faster than white sugar — not exactly a health win.",
                "Because it’s moister, brown sugar hardens and goes bad faster while white sugar stays usable for years.",
                "That soft, damp texture people like is also what shortens brown sugar's shelf life and makes it more prone to spoilage.",
                "White sugar lasts indefinitely; brown sugar doesn’t — extra moisture means less stability, not more purity.",
                "If anything, the moisture that makes brown sugar feel ‘fresh’ just makes it worse for storage and hygiene.",
                "The higher water content means brown sugar can go stale, harden, or even grow microbes faster than dry white sugar."
            ],

            # CON6 — More caramelisation, more tooth damage 
            [
                "Brown sugar caramelises faster and sticks to teeth longer, which can actually make it worse for dental health.",
                "That sticky texture people love? It clings to enamel and feeds bacteria longer than dry white sugar.",
                "Thanks to caramelisation, brown sugar coats teeth and gums, giving cavity-causing bacteria more time to do damage.",
                "If you care about health, especially dental health, brown sugar might be the worse option — it’s tackier and harder to rinse off.",
                "Dentists hate both, but brown sugar’s stickiness gives it extra points for decay potential.",
                "Calling brown sugar healthier doesn’t change the fact that it’s literally stickier sugar clinging to your teeth longer."
            ]
        ]
    },
    "writeOrType": {
        "label": "Children learn better by handwriting than by typing.",
        "pro": [
            # PRO1 — Fine motor skill development 
            [
                "Handwriting offers children more opportunities to develop their fine motor skills than typing does.",
                "Developing fine motor skills through handwriting helps children with everyday tasks like tying shoelaces and using utensils.",
                "Improving fine motor skills through handwriting enhances a child's precision and hand–eye coordination.",
                "By practising handwriting, children strengthen muscles in their hands and fingers, supporting dexterity and grip strength.",
                "Fine motor skill development from handwriting encourages concentration and patience.",
                "Strengthening fine motor control through handwriting builds coordination that supports both learning and independence."
            ],

            # PRO2 — Better memory retention
            [
                "Research shows handwriting enhances memory retention in children, improving understanding and long-term recall.",
                "Physically writing words helps children encode information more deeply than typing does.",
                "Handwriting activates brain regions linked to memory consolidation, leading to stronger retention of information.",
                "Children who handwrite tend to remember more because the process forces active thinking about each word.",
                "Writing by hand supports deeper cognitive processing and improved recall compared to passive typing.",
                "Handwriting engages memory in a way typing doesn’t — it’s slower, more deliberate, and mentally sticky."
            ],

            # PRO3 — Cognitive development (multi-sensory engagement)
            [
                "Handwriting engages multiple brain systems at once — motor, visual, and linguistic — boosting cognitive development.",
                "When children write by hand, they coordinate movement, vision, and thought, activating more of the brain.",
                "Handwriting is a multi-sensory learning experience that strengthens overall cognitive processing.",
                "Writing by hand integrates motor planning and language comprehension, which reinforces deeper understanding.",
                "The act of forming letters connects movement and perception, helping build neural pathways for learning.",
                "Handwriting exercises different parts of the brain at once, promoting holistic cognitive growth."
            ],

            # PRO4 — Improves spelling and grammar awareness
            [
                "Writing by hand encourages children to think carefully about spelling and grammar, improving their language skills.",
                "Handwriting forces attention to letter formation and word structure, reinforcing language accuracy.",
                "Because it’s slower, handwriting promotes better self-checking and correction of spelling mistakes.",
                "Children writing by hand tend to visualise words and sentences more clearly than when typing.",
                "Handwriting supports spelling and grammar awareness through deliberate, visual repetition.",
                "By forming each word manually, children internalise language rules more effectively than when typing."
            ],

            # PRO5 — Enhances focus and attention
            [
                "Handwriting demands more sustained focus, helping children strengthen their attention spans.",
                "Writing by hand slows thinking just enough to keep students mentally engaged with their work.",
                "Children who handwrite tend to stay more present in their task compared to when typing.",
                "Because it’s tactile and physical, handwriting helps channel attention and reduce distractions.",
                "Typing encourages multitasking; handwriting encourages mindfulness.",
                "The slower pace of handwriting helps children concentrate longer and think more deeply about content."
            ],

            # PRO6 — Improves comprehension and conceptual understanding
            [
               "Handwriting helps children understand material more deeply because they process it actively as they write.",
               "By forming each letter and word, students internalise meaning and structure better than when typing.",
               "Taking handwritten notes encourages summarising and rephrasing, which boosts comprehension.",
               "Handwriting promotes active learning — kids think while they write, not just copy.",
               "Studies show that children who handwrite retain key ideas better than those who type them verbatim.",
               "Forming letters by hand leads to deeper comprehension, as it requires integration of thought and motion."
            ]
        ],
        "con": [
            # CON1 — Faster processing and efficiency
            [
                "Typing allows children to process and record information faster, improving efficiency and productivity.",
                "Children can type more quickly than they can handwrite, letting them focus on ideas rather than mechanics.",
                "Typing helps students keep up with fast-paced lessons without losing track of key points.",
                "Typing enables faster revisions and note-taking, making it ideal for modern classrooms.",
                "The speed of typing supports active participation in lessons where handwriting would slow kids down.",
                "Typing streamlines the act of writing, allowing more time for thinking and less for forming letters."
            ],

            # CON2 — Builds digital literacy and modern skills
            [
                "Typing prepares children for a tech-driven world where digital fluency is essential.",
                "Keyboarding builds familiarity with technology, a core skill for modern education and careers.",
                "Encouraging typing early helps children become confident navigating digital platforms.",
                "Typing practice contributes to digital literacy, which is as vital today as handwriting once was.",
                "Modern learning demands technology integration — typing builds that competence from the start.",
                "Learning to type early gives children an edge in both school and future workplaces."
            ],

            # CON3 — Accessibility for children with motor difficulties
            [
                "Typing gives children with motor difficulties a fairer chance to express themselves and learn effectively.",
                "For kids who struggle with handwriting, typing can remove physical barriers to learning.",
                "Typing ensures inclusivity — children with fine motor challenges can still participate fully.",
                "Keyboard input lets all children contribute equally, regardless of handwriting ability.",
                "Typing reduces frustration and fatigue for students with coordination or motor impairments.",
                "For children with handwriting difficulties, typing can be empowering rather than limiting."
            ],

            # CON4 — Easier editing and revision
            [
                "Typing makes it easy to revise, reorganise, and refine ideas without messy erasing or rewriting.",
                "Children can experiment with drafts and edits more freely when typing.",
                "Typing encourages iterative thinking — kids can adjust ideas as they go without losing clarity.",
                "Editing text digitally helps children focus on improving content rather than worrying about neatness.",
                "Typing allows effortless correction of errors, supporting a more flexible writing process.",
                "Digital writing tools encourage reflection and redrafting — key habits for effective learning."
            ],

            # CON5 — Familiarity with technology and digital environments
            [
                "Typing exposes children to real-world technology tools, bridging schoolwork with future digital needs.",
                "Learning through typing helps kids grow comfortable with computers, apps, and digital workflows.",
                "Typing lessons double as tech education, fostering adaptability and comfort with devices.",
                "Children who type develop early confidence in using digital tools for creativity and collaboration.",
                "Typing builds hands-on familiarity with digital interfaces they’ll use throughout their education.",
                "The earlier kids master typing, the more natural technology feels as part of learning."
            ],

            # CON6 — Career and future readiness
            [
                "Typing skills are crucial for most future careers — the earlier kids learn, the better prepared they’ll be.",
                "Keyboard proficiency is a real-world skill every modern job requires to some degree.",
                "Typing helps bridge school learning and workplace readiness, giving children a long-term advantage.",
                "In today’s workforce, digital communication dominates — typing fluency is non-negotiable.",
                "Early exposure to typing builds competence for higher education and digital careers.",
                "Strong typing skills translate directly into employability in a technology-driven world."
            ]
        ]
    },
    "schooluniforms": {
        "label": "School uniforms are a good idea.",
        "pro": [
            # PRO1 — Promotes equality
            [
                "School uniforms promote equality by removing visible differences in wealth or status among students.",
                "Uniforms make school life fairer because everyone looks the same regardless of how much money their family has.",
                "By having all students wear the same clothes, uniforms reduce social pressure and help everyone feel equal.",
                "Uniforms prevent students from being judged or excluded based on what brands they wear or can’t afford.",
                "Wearing the same uniform puts everyone on equal footing, encouraging inclusion and reducing class-based divisions.",
                "Uniforms help level the playing field by taking appearance and fashion out of the equation entirely."
            ],

            # PRO2 — Saves money
            [
                "Parents only buy a few uniforms once instead of dozens of outfits — way cheaper in the long run.",
                "Uniforms save families from spending on fast fashion and constant trend cycles.",
                "It’s a one-time cost that lasts the year, not an endless stream of 'back to school' shopping hauls.",
                "With uniforms, parents don’t have to stress about their kids needing new clothes every term.",
                "School wardrobes get simpler and more affordable when everyone sticks to the same gear.",
                "One outfit for all days means less laundry drama, less spending, and more peace of mind."
            ],

            # PRO3 — Encourages discipline
            [
                "Wearing a school uniform helps students adopt a disciplined mindset before they even enter the classroom.",
                "Uniforms encourage structure and discipline by creating a clear boundary between leisure time and learning time.",
                "Putting on a uniform signals to students that it’s time to adopt a serious attitude and focus on schoolwork.",
                "Uniforms promote discipline by establishing consistent routines that prepare students mentally for the school day.",
                "By dressing uniformly, students learn the value of rules, preparation, and respect for shared standards.",
                "The daily act of wearing a uniform reinforces habits of order, focus, and responsibility that extend beyond school."
            ],

            # PRO4 — Reduces bullying
            [
                "School uniforms help reduce bullying by removing one of the main things kids get teased about — their clothes.",
                "When everyone wears the same uniform, there’s less opportunity to pick on others for not having fashionable or expensive outfits.",
                "Uniforms make it harder for students to judge or exclude others based on what brands they wear or can afford.",
                "By standardising how everyone looks, uniforms take away a common source of social pressure and appearance-based bullying.",
                "Wearing the same outfit helps minimise teasing or exclusion among students. School uniforms must be a part of anti-bullying strategies.",
                "Uniforms don’t end bullying completely, but they eliminate one easy reason kids target each other at school."
            ],

            # PRO5 — Represents school pride
            [
                "Wearing a uniform gives students a sense of pride in being part of their school community.",
                "Uniforms foster school pride by helping students feel like they represent something larger than themselves.",
                "Putting on school colours fosters a sense of identity, loyalty, and shared purpose among students.",
                "Uniforms act as a visible symbol of community, reminding students they’re part of the same team.",
                "Wearing a school uniform encourages pride and connection by making students feel recognisably linked to their school.",
                "Uniforms create a collective spirit — a reminder that everyone contributes to the same values and reputation."
            ],

            # PRO6 — Simplifies mornings
            [
                "School uniforms make mornings easier for students by removing the daily decision of what to wear.",
                "Having a set outfit saves time and reduces stress for both students and parents before school.",
                "Uniforms simplify the morning routine by eliminating arguments or indecision about clothes between students and parents.",
                "With school uniforms, getting ready becomes quick and predictable — no last-minute outfit chaos.",
                "Wearing the same thing every day helps families start the day calmer and more organised. School uniforms are a win for morning routines.",
                "School uniforms streamline mornings, especially for households with multiple children getting ready at once."
            ]
        ],
        "con": [
            # CON1 — Kills individuality
            [
                "School uniforms suppress individuality by taking away one of the few ways students can express who they are.",
                "Uniforms limit self-expression — clothing is often how kids explore identity, confidence, and personality.",
                "By making everyone look the same, uniforms can make students feel like clones instead of unique individuals.",
                "Uniform policies discourage creativity by removing fashion as a form of personal expression.",
                "For many young people, choosing what to wear is part of discovering who they are — uniforms strip that away.",
                "Uniforms prioritise conformity over individuality, sending the message that fitting in matters more than self-expression."
            ],

            # CON2 — Doesn’t stop bullying
            [
                "Uniforms don’t eliminate bullying; students just find new reasons to target each other.",
                "Even in schools with strict uniforms, kids still get teased for things like hair, shoes, or appearance.",
                "Bullies don’t stop being bullies because of a dress code — they simply focus on something else.",
                "Uniforms may hide surface differences, but they don’t address the deeper causes of bullying.",
                "If someone wants to bully, clothing isn’t what stops them — attitudes and school culture do.",
                "It’s unrealistic to think matching outfits can fix social cruelty or peer pressure."
            ],

            # CON3 — Expensive for some families
            [
                "School uniforms can be a financial burden, especially when schools require costly, branded designs.",
                "Families often spend more on required uniforms than they would on regular, everyday clothes.",
                "Uniform changes or strict rules often force parents to buy new sets each year, which adds up quickly.",
                "When schools mandate specific suppliers, prices rise and affordability becomes an issue for low-income families.",
                "Uniforms are meant to simplify things, but for many parents they’re just another expense to stress about.",
                "Buying and replacing multiple uniforms for growing children can become a recurring financial strain."
            ],

            # CON4 — Outdated control tactic
            [
                "Uniforms reflect an outdated idea of discipline based on control rather than personal responsibility.",
                "Uniforms come from a time when obedience was valued more than independence or creativity in students.",
                "Modern education should focus on teaching self-regulation, not enforcing conformity through dress codes.",
                "Uniforms feel like a relic of rigid, traditional schooling that prioritised uniformity over individuality.",
                "The whole idea of school uniforms comes from an outdated model of authority — it’s about control, not education.",
                "Uniforms represent an old-fashioned approach to order that no longer fits contemporary learning values."
            ],

            # CON5 — Comfort matters
            [
                "School uniforms are often uncomfortable, poorly fitted, and impractical for real weather conditions.",
                "Many uniforms prioritise formality over comfort, leaving students distracted or overheated during the day.",
                "It’s difficult to focus on learning when you’re wearing something stiff, itchy, or seasonally inappropriate.",
                "Uniforms rarely accommodate all body types, which can make some students feel self-conscious or excluded.",
                "Discomfort from ill-fitting uniforms can affect confidence and concentration in the classroom.",
                "If students are uncomfortable all day, they’re not more focused — just more aware of what they’re wearing."
            ],

             # CON6 — No proven academic benefit
            [
                "There’s no convincing evidence that wearing uniforms improves academic performance or behaviour.",
                "Uniforms may make schools look orderly, but studies don’t show consistent benefits for learning outcomes.",
                "The idea that uniforms increase focus is more tradition than science — research results are mixed at best.",
                "Schools with uniforms don’t necessarily perform better; the effect is largely symbolic rather than practical.",
                "Uniforms might change appearance, but they don’t automatically create better study habits or improve learning outcomes.",
                "Despite popular belief, the link between uniforms and academic success just isn’t supported by strong data."
            ]
        ]
    },

    "socialMediaChildren": {
        "label": "Social media is good for children.",
        "pro": [
            # PRO1 — Enhances social connections
            [
                "Social media helps children stay connected with friends and family, strengthening their social bonds and support systems.",
                "By using social media, children can maintain relationships with extended family members and friends, regardless of geographical distance.",
                "Connecting through social media enables children to build a sense of community and belonging with their friends and family.",
                "The ability to connect with friends and family on social media provides children with opportunities for emotional support and validation.",
                "Through social media, children have the chance to nurture meaningful connections with peers and relatives, contributing to their overall well-being.",
                "Using social media allows children to engage in regular communication with loved ones, promoting a sense of connection and belonging."
            ],

            # PRO2 — Develops digital literacy skills
            [
                "Engaging in social media helps children develop digital literacy skills, which are essential for navigating the digital world.",
                "Social media provides children with the opportunity to develop digital literacy skills, preparing them for success in a technology-driven society.",
                "Participating in social media platforms can help children acquire valuable digital literacy skills crucial for their future endeavors.",
                "By engaging with social media, children have the chance to cultivate digital literacy skills necessary for thriving in a technology-centric environment.",
                "Through social media interaction, children can enhance their digital literacy skills, gaining vital knowledge for the modern age.",
                "Using social media allows children to build essential digital literacy skills that will be invaluable as they progress into adulthood."
            ],

            # PRO3 — Access to educational content
            [
                "Social media provides access to a wide range of educational content, allowing children to explore diverse resources beyond traditional classrooms.",
                "Accessing educational content on social media platforms can enrich children's learning experience by offering a variety of resources beyond what is available in schools.",
                "Children can benefit from the access to educational content on social media, which expands their learning resources beyond the limitations of traditional classroom materials.",
                "Accessing educational content through social media platforms can enhance children's learning experience by providing diverse resources beyond traditional classrooms.",
                "Social media offers children the opportunity to access educational content that complements and enriches their learning journey outside the confines of traditional education.",
                "The availability of educational content on social media platforms empowers children to explore diverse resources that go beyond what is typically available in classroom settings."
            ],

            # PRO4 — Fosters creativity and self-expression
            [
                "Social media allows children to express their creativity and individuality, providing them with a platform to showcase their talents and ideas.",
                "Expressing creativity and individuality on social media gives children a space to share their unique perspectives and interests with a wider audience.",
                "Through social media, children can explore and express their individuality by sharing their creative works and personal experiences with others.",
                "On social media, children have the opportunity to express their creativity and showcase their unique talents, fostering self-expression and confidence.",
                "Social media enables children to creatively express themselves, allowing them to share their ideas, art, and passions with a diverse online community.",
                "By expressing creativity and individuality on social media, children can build confidence as they receive support for their unique perspectives and creative endeavors."
            ],

            # PRO5 — Exposure to diverse cultures
            [
                "Social media allows children to explore and learn about different cultures, expanding their knowledge and understanding of diversity.",
                "One of the benefits of social media for children is the opportunity to learn about different cultures, fostering a global perspective from a young age.",
                "Access to social media enables children to engage with diverse cultural content, promoting an appreciation for different traditions and customs.",
                "Through social media, children can connect with people from various backgrounds, gaining valuable insights into different cultures and traditions.",
                "Social media platforms provide a window to the world, allowing children to discover and appreciate diverse cultures beyond their immediate surroundings.",
                "Exposure to diverse cultural content on social media can enrich children's understanding of global perspectives and encourage curiosity about different ways of life."
            ],

            # PRO6 — Builds a sense of community
            [
                "Social media helps children build a sense of community by connecting them with like-minded peers, fostering supportive virtual environments.",
                "Building a sense of community on social media empowers children to connect with others who share similar interests, creating a supportive online environment.",
                "Children benefit from social media's ability to build a sense of community by connecting them with like-minded peers and creating supportive virtual environments.",
                "On social media, children can build a sense of community by connecting with peers who share their interests, fostering supportive virtual environments for interaction.",
                "The ability of social media to build a sense of community empowers children to connect with like-minded peers and create supportive virtual environments for shared interests.",
                "By building a sense of community on social media, children can connect with like-minded peers and create supportive virtual environments for shared interests."
            ]
        ],
        "con": [
            # CON1 — Exposure to inappropriate content
            [
                "Exposure to inappropriate content on social media can put children's innocence at risk and potentially cause psychological harm. We need to protect our kids from these dangers.",
                "The prevalence of inappropriate content on social media poses a serious risk to the innocence and well-being of our children. It's time to address this harmful exposure.",
                "Children are vulnerable to the harmful effects of inappropriate content on social media, risking their innocence and mental health. We must take action to safeguard them from this danger.",
                "Inappropriate content on social media can have detrimental effects on children, jeopardizing their innocence and mental well-being. It's crucial to address this issue for the safety of our kids.",
                "The exposure to inappropriate content on social media is a threat to the innocence and psychological well-being of children. We cannot ignore the risks associated with this harmful influence.",
                "Social media's exposure to inappropriate content puts children at risk, potentially causing psychological harm and impacting their innocence. It's imperative that we take steps to protect them from these dangers."
            ],

            # CON2 — Cyberbullying and harassment
            [
                "Cyberbullying and harassment on social media can have lasting effects on children's mental health, making it harmful for their well-being.",
                "Children are at risk of emotional trauma from cyberbullying and harassment on social media, making it a detrimental influence on their well-being.",
                "Social media's negative impact on children is evident through cyberbullying and harassment, causing lasting emotional trauma and affecting their well-being.",
                "The prevalence of cyberbullying and harassment on social media poses a significant threat to children's emotional well-being, making it harmful for them.",
                "Cyberbullying and harassment can lead to lasting emotional trauma for children using social media, highlighting its detrimental effect on their well-being.",
                "The damaging effects of cyberbullying and harassment make social media a harmful environment for children, impacting their emotional well-being."
            ],

            # CON3 — Negative impact on mental health
            [
                "The negative effects of social media on children's mental health are well-documented, with studies showing a strong link to anxiety and depression.",
                "Excessive use of social media has been found to have a detrimental impact on children's mental health, leading to increased levels of anxiety and low self-esteem.",
                "Research has consistently shown that heavy use of social media is associated with negative outcomes for children's mental health, including higher rates of depression and feelings of inadequacy.",
                "The harmful effects of social media on children's mental health cannot be overlooked, as it has been proven to contribute to heightened levels of anxiety and decreased self-worth.",
                "Studies have indicated that spending too much time on social media can have a damaging effect on children's mental well-being, contributing to symptoms of anxiety and low self-esteem.",
                "The detrimental influence of excessive social media usage on children's mental health is evident, with numerous studies linking it to increased levels of anxiety and lowered self-esteem."
            ],

            # CON4 — Distraction from schoolwork
            [
                "Excessive use of social media can distract children from their schoolwork, leading to a decline in academic performance and hindering their learning potential.",
                "The constant notifications and updates on social media can divert children's attention from their schoolwork, impacting their ability to focus and succeed academically.",
                "Social media's addictive nature can lure children away from important school tasks, affecting their ability to concentrate and excel in their studies.",
                "Frequent use of social media may lead to procrastination among children, resulting in incomplete or subpar school assignments and negatively impacting their educational progress.",
                "The allure of social media often leads children to prioritize scrolling through feeds over completing homework, ultimately impeding their academic growth and success.",
                "Engaging with social media during study time can disrupt children's concentration and productivity, potentially leading to lower grades and reduced academic achievement."
            ],

            # CON5 — Potential addiction to technology
            [
                "Excessive use of social media can lead to potential addiction to technology, causing negative behavioral patterns and withdrawal symptoms in children.",
                "Children are at risk of potential addiction to technology through excessive use of social media, which can lead to negative behavioral patterns and withdrawal symptoms.",
                "Potential addiction to technology is a concern for children due to excessive use of social media, leading to negative behavioral patterns and withdrawal symptoms.",
                "The excessive use of social media can result in potential addiction to technology, causing negative behavioral patterns and withdrawal symptoms in children.",
                "Children may develop potential addiction to technology through excessive use of social media, leading to negative behavioral patterns and withdrawal symptoms.",
                "Excessive use of social media by children can lead to potential addiction to technology, resulting in negative behavioral patterns and withdrawal symptoms."
            ],

            # CON6 — Privacy and security risks
            [
                "Social media puts children at risk by exposing their personal information to privacy and security threats. We must prioritize their online safety.",
                "The privacy and security risks associated with social media can jeopardize children's personal information. Their protection should be our top priority.",
                "Children's online safety is at risk due to the privacy and security threats posed by social media. It's crucial to address these concerns for their protection.",
                "Privacy and security risks on social media can compromise the safety of children's personal information. Protecting them should be paramount.",
                "Exposing children to privacy and security risks on social media threatens their personal information. Safeguarding their online presence is essential.",
                "The privacy and security risks linked to social media pose a threat to children's personal information, requiring us to prioritize their protection."
            ]
        ]
    },
    "sodiumBatteries": {
        "label": "Sodium-ion batteries will replace lithium-ion.",
        "pro": [
            # PRO1 — Lower cost advantage
            [
                "The lower cost of sodium enables the production of more affordable energy storage solutions, paving the way for sodium-ion batteries to dominate the market.",
                "With its lower cost, sodium presents a compelling case for widespread adoption in battery technology, making sodium-ion batteries a promising alternative to lithium-ion.",
                "Sodium's affordability offers a viable solution for reducing the overall cost of battery production, propelling sodium-ion technology into the spotlight as a practical and economical choice.",
                "By leveraging the lower cost of sodium, manufacturers can develop energy storage systems at a reduced price point, positioning sodium-ion batteries as an economically advantageous option.",
                "The competitive advantage provided by the lower cost of sodium positions sodium-ion batteries as an appealing and financially feasible choice for future energy storage needs.",
                "Capitalising on the lower cost of sodium opens up opportunities for creating budget-friendly energy storage solutions with sodium-ion batteries leading the charge in affordability."
            ],

            # PRO2 — Abundant resources
            [
                "The abundance of sodium resources makes sodium-ion batteries a promising alternative to lithium-ion for sustainable energy storage solutions.",
                "With abundant sodium resources, sodium-ion batteries are poised to revolutionise energy storage, offering a sustainable alternative to lithium-ion.",
                "Abundant sodium resources open the door for sodium-ion batteries to become the leading choice for sustainable energy storage, surpassing lithium-ion.",
                "Sodium-ion batteries have the potential to outpace lithium-ion thanks to abundant sodium resources, paving the way for sustainable energy storage solutions.",
                "The availability of abundant sodium resources positions sodium-ion batteries as a compelling replacement for lithium-ion in sustainable energy storage.",
                "Abundant sodium resources create an opportunity for sodium-ion batteries to excel, offering a sustainable alternative that could surpass lithium-ion in energy storage technology."
            ],

            # PRO3 — Enhanced safety
            [
                "Sodium-ion batteries offer enhanced safety features, making them a safer alternative to lithium-ion for electronic devices and electric vehicles.",
                "The safety advantages of sodium-ion batteries over lithium-ion make them an attractive option for widespread use in electronic devices and electric vehicles.",
                "With superior safety characteristics compared to lithium-ion, sodium-ion batteries are poised to revolutionise the energy storage industry.",
                "The enhanced safety profile of sodium-ion batteries positions them as a compelling replacement for lithium-ion in electronic devices and electric vehicles.",
                "Sodium-ion batteries promise improved safety features, paving the way for their adoption as a safer alternative to lithium-ion.",
                "Compared to lithium-ion, sodium-ion batteries offer advanced safety benefits, making them a promising choice for energy storage in electronic devices and electric vehicles."
            ],

            # PRO4 — Environmental sustainability
            [
                "Sodium-ion batteries are a greener choice for sustainable energy solutions due to their lower environmental impact.",
                "Compared to traditional lithium-ion alternatives, sodium-ion batteries offer a greener choice with less environmental damage.",
                "Lower environmental impact is one of the key advantages of sodium-ion batteries, making them a greener option for sustainable energy solutions.",
                "Choosing sodium-ion batteries over traditional lithium-ion options means opting for a greener solution with less environmental harm.",
                "The reduced environmental impact of sodium-ion batteries makes them a more environmentally friendly choice compared to lithium-ion.",
                "When it comes to sustainability, sodium-ion batteries stand out with their smaller environmental footprint compared to lithium-ion options."
            ],

            # PRO5 — Larger battery capacity potential
            [
                "Sodium-ion technology's potential for larger battery capacity promises extended use in renewable energy storage and electric mobility.",
                "The potential for larger battery capacity with sodium-ion technology makes it a promising choice for high-demand applications like renewable energy storage and electric mobility.",
                "With the potential for larger capacity, sodium-ion technology is poised to meet the demands of renewable energy storage and electric mobility.",
                "The potential for larger capacity sets sodium-ion technology apart, making it ideal for renewable energy storage and electric mobility.",
                "Sodium-ion technology's larger battery potential opens doors for extended use in renewable energy and transport applications.",
                "In high-demand applications such as renewable energy storage and electric mobility, sodium-ion technology's potential for larger battery capacity shines through."
            ],

            # PRO6 — Comparable energy density
            [
                "Sodium-ion batteries offer a promising alternative to lithium-ion due to their similar energy density, potentially revolutionising the industry.",
                "The comparable energy density of sodium-ion batteries to lithium-ion ones suggests sodium-based technology could soon power more devices.",
                "Similar energy density between sodium-ion and lithium-ion batteries indicates sodium-based technology can compete with established lithium options.",
                "With similar energy density to lithium-ion, sodium-ion batteries hold great potential as a cost-effective and sustainable energy solution.",
                "Sodium-ion batteries, boasting comparable energy density to their lithium counterparts, could transform the landscape of battery technology.",
                "The similarity in energy density between sodium-ion and lithium-ion batteries signals a major step forward in advancing sodium-based technology."
            ]
        ],
        "con": [
            # CON1 — Shorter cycle life
            [
                "The shorter cycle life of sodium-ion batteries hinders their potential to replace lithium-ion in the market.",
                "Sodium-ion batteries, due to their shorter cycle life, face challenges in replacing lithium-ion.",
                "Shorter cycle life is a major drawback for sodium-ion batteries aspiring to replace lithium-ion.",
                "The limited cycle life of sodium-ion batteries is a key obstacle to their adoption over lithium-ion.",
                "Sodium-ion batteries' shorter cycle life limits their ability to compete with lithium-ion in the market.",
                "With a shorter cycle life, sodium-ion batteries struggle to match the longevity of lithium-ion counterparts."
            ],

            # CON2 — Lower efficiency
            [
                "Sodium-ion batteries may be cheaper to produce, but their lower efficiency compared to lithium-ion is a major drawback.",
                "While sodium-ion batteries offer a promising alternative, their lower efficiency remains a significant obstacle for adoption.",
                "The less efficient nature of sodium-ion batteries has hindered their ability to compete with the dominance of lithium-ion in the market.",
                "Despite potential cost savings, the lower efficiency of sodium-ion batteries limits their viability as a replacement for lithium-ion.",
                "The debate over replacing lithium-ion with sodium-ion revolves around efficiency — sodium simply performs worse.",
                "The lower energy efficiency of sodium-ion batteries reduces their competitiveness in large-scale applications."
            ],

            # CON3 — Supply chain disadvantage
            [
                "The established supply chain for lithium-ion batteries gives them a significant advantage over sodium-ion in the market.",
                "Lithium-ion's established supply chain ensures its dominance, making it difficult for sodium-ion batteries to compete.",
                "With a global supply chain already in place, lithium-ion batteries maintain an edge that sodium-ion can’t yet match.",
                "Sodium-ion faces material and logistical challenges while lithium-ion benefits from decades of infrastructure.",
                "Lithium-ion’s stable supply chain is a huge barrier for sodium-ion alternatives trying to scale.",
                "Sodium-ion batteries are new — lithium-ion’s established ecosystem keeps it safely on top for now."
            ],

            # CON4 — Maturity of lithium-ion technology
            [
                "The maturity of lithium-ion technology gives it a strong advantage over sodium-ion in the current market.",
                "Given its more mature development, lithium-ion remains better positioned than sodium-ion for large-scale use.",
                "Lithium-ion’s proven reliability makes it less likely to be replaced by sodium-ion anytime soon.",
                "Sodium-ion batteries face an uphill battle against the refined and well-understood lithium-ion systems.",
                "Lithium-ion’s extensive maturity makes it a stable, proven choice for manufacturers and investors.",
                "Sodium-ion is still experimental compared to lithium-ion’s decades of proven performance."
            ],

            # CON5 — Lower energy density
            [
                "The higher energy density of lithium-ion makes it a more attractive option compared to sodium-ion batteries.",
                "Lithium-ion’s superior energy density gives it a clear performance edge in compact applications.",
                "When it comes to energy density, lithium-ion outperforms sodium-ion, making it the preferred choice.",
                "Lithium-ion’s energy density advantage keeps it dominant in phones, laptops, and electric vehicles.",
                "Sodium-ion batteries can’t yet match lithium-ion’s power-to-weight ratio — a crucial limitation.",
                "With higher energy density, lithium-ion remains the frontrunner in battery technology over sodium-ion."
            ],

            # CON6 — Slower charging performance 
            [
                "Sodium-ion batteries generally charge more slowly than lithium-ion, reducing their appeal for everyday devices.",
                "Slower charging times make sodium-ion less practical for consumers who expect quick top-ups from their batteries.",
                "Charging speed remains a major disadvantage for sodium-ion compared to the fast-charging capabilities of lithium-ion.",
                "While lithium-ion supports rapid charging, sodium-ion's slower rates limit its usefulness in high-demand applications.",
                "Sodium-ion batteries struggle to compete with lithium-ion partly because they take longer to reach a full charge.",
                "For technologies that rely on fast charging, sodium-ion simply can't match lithium-ion's performance."
            ]
        ]
    },

    "hydraulicFracturing": {
        "label": "Hydraulic fracturing for gas production should be encouraged.",
        "pro": [
            # PRO1 — Energy independence
            [
                "Hydraulic fracturing helps nations rely less on imported fuel, strengthening domestic energy security and resilience.",
                "Encouraging hydraulic fracturing gives countries more control over their own energy supply instead of depending on volatile global markets.",
                "Hydraulic fracturing keeps energy production within the country, reducing imports and increasing national independence.",
                "Developing local gas reserves through hydraulic fracturing supports energy independence and protects against international price shocks.",
                "Expanding hydraulic fracturing means keeping jobs, resources, and revenue within national borders.",
                "Energy security improves when we produce our own gas instead of relying on unstable foreign suppliers."
            ],

            # PRO2 — Rural economic development
            [
                "Hydraulic fracturing brings infrastructure, investment, and long-term employment to struggling rural areas.",
                "The hydraulic fracturing industry revitalises rural economic development by creating jobs, new businesses, and local economic activity.",
                "Rural communities near hydraulic fracturing sites often see improved roads, more services, and economic renewal.",
                "Rural regions benefit from hydraulic fracturing through increased local tax revenue and long-term growth opportunities.",
                "Encouraging hydraulic fracturing can lift struggling rural economies that have few other industries left.",
                "Hydraulic fracturing operations stimulate local development — from housing demand to small business expansion."
            ],

            # PRO3 — Technological progress
            [
                "Modern hydraulic fracturing is far cleaner and more efficient than earlier methods, thanks to improved drilling and waste management technologies.",
                "Modern technology has made hydraulic fracturing safer, with advanced monitoring systems that minimise leaks and contamination.",
                "Innovation in drilling has reduced risks and improved efficiency in hydraulic fracturing operations.",
                "Progress in hydraulic fracturing technologies recycle water, capture gas leaks, and limit environmental footprint. Compared to older systems, they are more efficient and less damaging.",
                "Modern hydraulic fracturing sites now recycle most of their wastewater — it’s not the same dirty process it was in the past.",
                "Remote sensors and AI monitoring mean hydraulic fracturing today is tracked in real time for leaks and pressure changes — far safer than the old image people still have."
            ],

            # PRO4 — Cleaner than coal
            [
                "Natural gas from hydraulic fracturing burns cleaner than coal, producing significantly less carbon dioxide per unit of energy.",
                "Hydraulic fracturing provides access to natural gas that emits fewer pollutants and greenhouse gases than coal.",
                "Switching from coal to gas produced through hydraulic fracturing can reduce air pollution and cut carbon emissions.",
                "Gas from hydraulic fracturing helps power grids transition away from dirtier coal plants while keeping the lights on.",
                "Encouraging hydraulic fracturing supports cleaner energy compared to the coal-heavy alternatives we’ve relied on for decades.",
                "Hydraulic fracturing makes it easier to replace coal with a cleaner-burning fuel while renewable capacity grows."
            ],

            # PRO5 — Bridge to renewables
            [
                "Natural gas from hydraulic fracturing is a realistic bridge fuel while renewable infrastructure scales up.",
                "Until renewables can fully meet demand, hydraulic fracturing provides a more sustainable stopgap than burning coal.",
                "Hydraulic fracturing supports a smoother energy transition by supplying reliable power while renewable systems expand.",
                "It’s better to pursue hydraulic fracturing now for cleaner gas than to fall back on coal while waiting for renewables to mature.",
                "Hydraulic fracturing buys time to build up renewable capacity without facing energy shortages.",
                "Gas from hydraulic fracturing can complement intermittent renewables, keeping energy stable during the transition phase."
            ],

            # PRO6 — Energy security during global instability
            [
                "Hydraulic fracturing strengthens national resilience against global energy shocks — supply crises hit harder when you depend on imports.",
                "In times of geopolitical tension, producing gas through hydraulic fracturing keeps prices stable and homes powered.",
                "Hydraulic fracturing acts as a national safety net — when foreign supplies are disrupted, domestic production keeps the lights on.",
                "Encouraging hydraulic fracturing reduces vulnerability to global conflicts that can cripple energy imports overnight.",
                "During global instability, countries with strong hydraulic fracturing capacity maintain steady energy supplies and stable economies.",
                "Hydraulic fracturing gives nations energy independence at a time when global supply chains are more fragile than ever."
            ]
        ],
        "con": [
            # CON1 — Local environmental harm
            [
                "Hydraulic fracturing contaminates groundwater, harms wildlife, and leaves long-lasting environmental scars in local communities.",
                "Communities near hydraulic fracturing sites often face polluted water supplies and degraded ecosystems.",
                "Hydraulic fracturing’s local damage — from water contamination to habitat loss — outweighs its economic benefits.",
                "Reports of dying livestock and polluted wells show that hydraulic fracturing isn’t harmless to local environments.",
                "The long-term impacts on local communities can be severe, with health risks and economic costs that persist long after drilling ends.",
                "Local environments bear the brunt of hydraulic fracturing’s side effects — contamination, habitat loss, and chemical runoff."
            ],

            # CON2 — Climate change impact
            [
                "Methane leaks from hydraulic fracturing sites are a major contributor to global warming — calling it ‘clean’ is misleading.",
                "Gas extracted through hydraulic fracturing might burn cleaner, but methane emissions erase those climate benefits quickly.",
                "Encouraging hydraulic fracturing locks us into more fossil fuel use at a time when we should be cutting global emissions.",
                "Methane released from hydraulic fracturing wells is dozens of times more potent than CO₂ in trapping heat.",
                "Hydraulic fracturing’s greenhouse gas footprint undermines global climate goals, no matter how efficient it gets.",
                "You can’t call hydraulic fracturing ‘climate-friendly’ when methane leaks make it nearly as bad as coal."
            ],

            # CON3 — Earthquake risk
            [
                "Injecting high-pressure fluids underground during hydraulic fracturing destabilises rock layers and has been linked to small earthquakes.",
                "Hydraulic fracturing operations have caused measurable seismic activity in multiple regions.",
                "Seismic tremors near hydraulic fracturing wells show that underground injection isn’t as safe as industry claims.",
                "Communities near hydraulic fracturing sites report increased seismic events after drilling begins.",
                "Hydraulic fracturing-induced tremors might be minor, but they prove the process can disrupt geological stability.",
                "We shouldn’t encourage practices that literally shake the ground beneath people’s homes."
            ],

            # CON4 — Short-term distraction from renewables
            [
                "Hydraulic fracturing delays real investment in renewables — it’s a short-term fix that keeps us dependent on fossil fuels.",
                "Every dollar spent on hydraulic fracturing is a dollar not spent on solar, wind, or storage innovation.",
                "Hydraulic fracturing props up the fossil fuel industry instead of helping us move toward long-term clean energy solutions.",
                "Promoting hydraulic fracturing sends the wrong signal — that we can delay real climate action while drilling continues.",
                "Hydraulic fracturing is a distraction that slows down the renewable transition by keeping fossil fuels profitable.",
                "The ‘bridge fuel’ argument often becomes a crutch, delaying serious renewable investment."
            ],

            # CON5 — Boom-bust economics and false prosperity
            [
                "Hydraulic fracturing creates short-term booms that vanish once wells dry up, leaving towns with debt and empty houses.",
                "Jobs from hydraulic fracturing are temporary — when drilling slows, economies collapse overnight.",
                "Hydraulic fracturing brings a wave of spending, then a crash. The economic whiplash leaves towns worse off than before.",
                "Relying on hydraulic fracturing for growth is risky — it fuels boom-bust cycles instead of building lasting industries.",
                "When the rigs move on, so do the workers. Hydraulic fracturing towns are left with unemployment, pollution, and broken promises.",
                "The short-term prosperity from hydraulic fracturing often masks deeper economic fragility — it’s not sustainable development."
            ],

            # CON6 — Water waste
            [
                "Hydraulic fracturing consumes millions of litres of water per well — a major issue in drought-prone regions.",
                "Using clean water for hydraulic fracturing when towns face shortages is reckless and unsustainable.",
                "Each hydraulic fracturing operation uses enough water to supply small towns — it’s an enormous waste.",
                "Hydraulic fracturing’s water footprint makes it incompatible with long-term sustainability goals.",
                "During droughts, hydraulic fracturing competes directly with farms and households for water supply.",
                "You can’t call it responsible resource management when hydraulic fracturing drains water faster than it extracts gas."
            ]
        ]
    },

    "onlineLearning": {
        "label": "Online learning is as effective as traditional classroom learning.",
        "pro": [
            # PRO1 — Flexibility and self-pacing
            [
                "Online classes let students learn at their own pace — not stuck in a lecture when they’re half-asleep.",
                "You can pause, rewind, or revisit learning material whenever you want — no need to keep up with the fastest person in the room.",
                "Self-paced lessons mean students learn at their own rhythm instead of being dragged along by the timetable.",
                "Online learning lets you work around your best focus times — whether that’s early morning or late night.",
                "You don’t miss learning time just because of travel or illness — online flexibility keeps you on track.",
                "The freedom to pace yourself means fewer missed lessons and better long-term retention."
            ],

            # PRO2 — Access and inclusion
            [
                "People in rural areas or with disabilities can finally access courses they’d never reach in person — that’s a huge equaliser.",
                "Online classes open education to people who can’t commute, from parents to shift workers to students abroad.",
                "For students with health issues or mobility limits, online access means education on equal terms.",
                "Digital learning breaks down geographic and physical barriers that often block traditional education.",
                "Accessibility features like captions, transcripts, and screen readers make online learning far more inclusive.",
                "More people can participate, regardless of where they live or what barriers they face physically or financially."
            ],

            # PRO3 — Data-driven feedback
            [
                "Online platforms can track how long you spend on each question and adapt lessons instantly — no teacher can do that in real time.",
                "Algorithms can flag when a student is struggling long before grades show it — that’s smart teaching support.",
                "With digital learning, teachers get real analytics on who’s engaging and who’s falling behind.",
                "You get automated feedback immediately instead of waiting for the next class or marking cycle.",
                "Adaptive learning tech means each student’s experience is personalised instead of one-size-fits-all.",
                "The data side of online learning makes teaching more targeted and learning more efficient."
            ],

            # PRO4 — Lower stress, higher comfort
            [
                "Students learn better without the social pressure of classrooms — no eyes on you, no fear of asking questions.",
                "Being at home means less anxiety and more focus — you can take breaks when needed and rewatch what you missed.",
                "Online learning removes distractions like noisy classmates or rigid school rules that don’t suit everyone.",
                "Lots of people thrive in calm, private environments — online learning lets them focus on content, not performance.",
                "Comfortable settings help anxious students absorb material better than stressful classrooms.",
                "Less pressure and more control often translate to better retention and confidence."
            ],

            # PRO5 — Global collaboration
            [
                "Online learning connects students across countries and cultures — you get perspectives you’d never hear in one local classroom.",
                "Group projects can now involve people from four continents — that’s real-world collaboration training.",
                "Studying online exposes you to classmates and experts you’d never meet in person.",
                "Cross-cultural discussions online help broaden worldviews and challenge local assumptions.",
                "Learning alongside peers from different time zones builds global awareness and digital communication skills.",
                "Online spaces make international learning communities possible in a way physical classrooms rarely can."
            ],

            # PRO6 — Real-world skill relevance
            [
                "Online learning mirrors how modern jobs work — digital teamwork, time management, and self-discipline.",
                "Learning online builds practical skills like video communication, project coordination, and remote collaboration necessary for the modern workforce.",
                "Employers value people who can learn independently online — it’s a 21st-century skill in itself.",
                "Getting comfortable with tools like Zoom or Google Docs during study is direct career prep.",
                "The ability to stay productive remotely is one of the most transferable skills students can gain from online study.",
                "Online learning teaches the same soft skills remote jobs require: self-motivation, adaptability, and communication."
            ]
        ],
        "con": [
            # CON1 — Weaker engagement and focus
            [
                "Let’s be real — watching lectures on your laptop means multitasking, zoning out, and constant distractions.",
                "It’s way too easy to have another tab open or scroll your phone while class is playing in the background.",
                "Online classes often lack the same level of interactivity as in-person ones. Focus and engagement drop off quickly.",
                "Sitting alone with a screen just doesn’t hold attention the same way — it’s easier to mentally check out.",
                "Teachers can’t keep everyone engaged online the way they can face-to-face in a shared space.",
                "Most people underestimate how hard it is to stay focused on digital lessons without the structure of a classroom."
            ],

            # CON2 — Loss of social connection
            [
                "You don’t build friendships or group energy over Zoom — that sense of belonging is what keeps people motivated.",
                "Online students miss the casual hallway chats and shared lunches that make learning feel human.",
                "Community and collaboration suffer when everything happens in breakout rooms and chat boxes.",
                "Online classes can’t replace the relationships built through face-to-face discussion and teamwork.",
                "When learning happens in isolation, motivation and emotional support drop off quickly.",
                "Students often feel disconnected online — friendships, mentorships, and collaboration all take a hit."
            ],

            # CON3 — Limited hands-on experience
            [
                "You can’t replicate hands-on tasks like lab experiments, art studios, or clinical placements through a screen.",
                "Fields like medicine, engineering, and fine arts need hands-on work — you can’t learn those purely online.",
                "Tactile learning just doesn’t translate digitally; some subjects require physical presence and materials.",
                "Online simulations help, but they’re not the same as real-world environments or equipment.",
                "When it comes to hands-on skills, no software can fully replace being in the room.",
                "Practical learning loses depth online — theory alone isn’t enough in many fields."
            ],

            # CON4 — Digital inequality
            [
                "Online learning assumes everyone has access to fast Wi-Fi and a quiet space — a big assumption for many students.",
                "Technical problems or limited access can instantly put poorer students at a disadvantage.",
                "Not everyone owns a good laptop or stable internet — that gap shows up fast in online learning outcomes.",
                "Access inequality means some students are fighting connection issues while others are already done with class.",
                "Online learning can widen the digital divide between rich and poor students.",
                "When learning depends on tech access, inequality moves from the classroom to the home."
            ],

            # CON5 — Teacher-student disconnect
            [
                "It’s harder for teachers to read the room, spot confusion, or offer spontaneous help when everyone’s just a square on screen.",
                "You lose the subtle nonverbal cues — confusion, enthusiasm, frustration — that teachers rely on to adapt their lessons.",
                "Without face-to-face connection, it’s easy for students to slip through the cracks unnoticed.",
                "Even the best teachers struggle to create genuine connection and engagement through a webcam.",
                "Online teaching flattens personality — it’s harder to build trust or inspire students when it’s all digital.",
                "The human element of teaching — empathy, humour, encouragement — doesn’t transmit well over a screen."
            ],

                        # CON6 — Investment follows popularity 
            [
                "Rising popularity attracts investment in production, keeping perfect avocados plentiful.",
                "Investor interest in avocados supports abundant supplies of perfect ones.",
                "Popularity-driven investment guarantees continued availability of perfect avocados.",
                "Greater consumer interest spurs production investment, maintaining accessibility.",
                "Booming demand draws capital to production, securing steady supply.",
                "Surging popularity leads to more production investment — and more perfect avocados."
            ]
        ]
    },

    "charitableGiving": {
        "label": "Charitable giving will increase over the next three years.",
        "pro": [
            # PRO1 — Tax incentives
            [
                "Tax incentives for donations provide a strong motivation for individuals to increase their charitable giving over the next three years.",
                "The potential tax benefits from charitable donations will likely lead to a rise in overall giving over the next three years.",
                "With tax incentives in place, more people are expected to contribute to charitable causes, leading to an increase in giving over the next three years.",
                "The prospect of tax deductions for donations can be a driving force behind an upsurge in charitable giving over the next three years.",
                "As tax incentives encourage donations, we anticipate a significant growth in charitable giving over the next three years.",
                "The availability of tax incentives is poised to drive up charitable contributions significantly over the next three years."
            ],

            # PRO2 — Growing awareness of social issues
            [
                "The growing awareness of social issues is expected to drive an increase in charitable giving over the next three years, as more people feel compelled to support causes that address these pressing concerns.",
                "As society becomes more aware of social issues, there is a strong likelihood that charitable giving will see a significant rise over the next three years, reflecting a greater commitment to addressing these challenges.",
                "With a growing awareness of social issues, it's anticipated that charitable giving will surge over the next three years, driven by an increased desire to contribute towards positive change in our communities.",
                "The increasing awareness of social issues is poised to fuel higher levels of charitable giving over the next three years, as individuals and organisations prioritise making meaningful contributions towards addressing these critical societal concerns.",
                "Amidst growing awareness of social issues, there's a prevailing expectation for charitable giving to escalate over the next three years, propelled by an amplified sense of responsibility towards supporting initiatives that tackle these pressing challenges.",
                "Anticipate an upsurge in charitable giving over the next three years due to the growing awareness of social issues, motivating individuals and corporations alike to play a more active role in addressing key societal concerns."
            ],

            # PRO3 — Corporate social responsibility
            [
                "As corporate social responsibility continues to grow, more companies are expected to increase their charitable giving over the next three years.",
                "With the emphasis on corporate social responsibility, a surge in charitable giving is anticipated as companies prioritise philanthropic efforts.",
                "The trend of heightened corporate social responsibility is set to drive an upsurge in charitable donations over the next three years.",
                "Companies focusing on corporate social responsibility are likely to boost charitable giving in the coming years, benefitting philanthropic causes.",
                "Amidst increasing corporate social responsibility initiatives, a rise in charitable giving is projected as businesses allocate more resources towards philanthropy.",
                "The wave of corporate social responsibility commitments will lead to a rise in charitable contributions over the next three years, reflecting a commitment to philanthropy."
            ],

            # PRO4 — Advancements in online donation platforms
            [
                "Advancements in online donation platforms will make it more convenient for people to contribute to charitable causes, leading to an increase in charitable giving over the next three years.",
                "The ease of donating through online platforms will likely result in a surge of charitable giving over the next three years, as individuals embrace the convenience and accessibility.",
                "With advancements in online donation platforms, donating to charities will become effortless, potentially driving a significant uptick in charitable giving over the next three years.",
                "Online donation platforms are evolving rapidly, creating new opportunities for people to support causes they care about, which could lead to a rise in charitable giving over the next three years.",
                "The increasing sophistication of online donation platforms is expected to fuel a notable growth in charitable giving over the next three years, as more individuals embrace digital philanthropy.",
                "As online donation platforms continue to advance, we can anticipate a noteworthy increase in charitable giving over the next three years due to heightened accessibility and ease of use."
            ],

            # PRO5 — Generational shift towards philanthropy
            [
                "The generational shift towards philanthropy is driving an increase in charitable giving, as younger demographics prioritise social causes over the next three years.",
                "As millennials and Gen Z prioritise social causes, a generational shift towards philanthropy will spur an increase in charitable giving over the next three years.",
                "Charitable giving is set to increase over the next three years due to a generational shift towards philanthropy, with younger demographics prioritising social causes like never before.",
                "A generational shift towards philanthropy among younger demographics will drive an increase in charitable giving over the next three years, as millennials and Gen Z continue to prioritise social causes.",
                "Over the next three years, charitable giving will rise as a result of a generational shift towards philanthropy, driven by the increased focus on social causes among younger demographics.",
                "With a generational shift towards philanthropy and a focus on social causes among younger demographics, charitable giving is expected to increase significantly over the next three years."
            ],

            # PRO6 — Positive societal impact
            [
                "Increased charitable giving over the next three years will lead to visible results that inspire greater levels of philanthropy.",
                "The positive impact of charitable giving on society will drive an increase in donations over the next three years, benefiting those in need.",
                "As society experiences the positive impact of charitable giving, donations are expected to increase significantly in the next three years.",
                "Charitable giving's positive impact on society will motivate a surge in donations over the next three years, benefiting various causes.",
                "With its positive effects on society, charitable giving is poised to see a significant increase in donations within the next three years.",
                "The visible benefits of charitable giving on society will drive an increase in donations over the next three years, fostering greater philanthropic support."
            ]
        ],
        "con": [
            # CON1 — Economic uncertainty
            [
                "Economic uncertainty may reduce disposable income, impacting charitable giving over the next three years.",
                "With economic uncertainty looming, there's a possibility of reduced disposable income affecting charitable giving in the near future.",
                "The potential decrease in charitable giving over the next three years could be influenced by economic uncertainty and its impact on disposable income.",
                "Given the current economic uncertainty, there's concern about a possible decrease in charitable giving due to reduced disposable income.",
                "Charitable giving might face challenges in the next three years as economic uncertainty could lead to a reduction in disposable income.",
                "The uncertain economic outlook may hamper charitable giving over the next three years by limiting disposable income."
            ],

            # CON2 — Personal financial challenges
            [
                "Many individuals may prioritise their personal financial challenges over charitable giving in the next few years.",
                "Due to personal financial challenges, people might reconsider their charitable donations in the upcoming years.",
                "The shift in priorities caused by personal financial challenges could lead to a decrease in charitable giving over the next three years.",
                "Personal financial challenges may cause individuals to rethink their charitable contributions in the coming years.",
                "In light of personal financial challenges, many individuals may scale back on their charitable donations in the next few years.",
                "The current shift in priorities due to personal financial challenges may lead to a decline in charitable giving over the next three years."
            ],

            # CON3 — Corporate financial constraints
            [
                "Many companies are facing financial constraints, leading to a decrease in corporate donations and potentially stagnating charitable giving over the next three years.",
                "As corporate profits shrink, so do their charitable donations. This trend could lead to a plateau or decline in overall charitable giving over the next three years.",
                "Financial pressures on businesses may result in reduced corporate donations, which could impact the growth of charitable giving over the next three years.",
                "With many companies experiencing financial strain, there's a risk of decreased corporate donations affecting overall charitable giving over the next three years.",
                "The current economic climate is putting a strain on corporate budgets, potentially resulting in less support for charities and a possible downturn in overall charitable giving over the next three years.",
                "As businesses tighten their belts due to financial constraints, we may see a slowdown or reduction in charitable giving over the next three years."
            ],

            # CON4 — Decrease in government funding
            [
                "Potential decrease in government funding for charitable organisations may hinder the growth of charitable giving over the next three years.",
                "The potential decrease in government funding for charitable organisations could impact the ability of charities to attract donations in the coming years.",
                "With a potential decrease in government funding for charitable organisations, there might be less financial support available for charitable giving in the next three years.",
                "Given the potential decrease in government funding for charitable organisations, it's likely that there will be challenges ahead for charitable giving over the next three years.",
                "A potential decrease in government funding for charitable organisations may create hurdles for increasing charitable giving over the next three years.",
                "The potential decrease in government funding for charitable organisations suggests a challenging environment ahead for charitable giving over the next three years."
            ],

            # CON5 — Competing demands for resources
            [
                "Competing demands for resources during times of crisis may limit the ability of individuals and organisations to allocate funds towards charitable giving in the next three years.",
                "During times of crisis, competing demands for resources could lead to a decrease in available funds for charitable giving over the next three years.",
                "The presence of competing demands for resources during times of crisis may hamper the potential growth of charitable giving over the next three years.",
                "Given competing demands for resources during times of crisis, it is likely that charitable giving will face challenges in increasing over the next three years.",
                "Times of crisis often see competing demands for resources, potentially hindering the growth of charitable giving over the next three years.",
                "Competing demands for resources during times of crisis may result in reduced capacity for individuals and organisations to contribute to charitable giving within the next three years."
            ],

            # CON6 — Uncertainty about impact and effectiveness
            [
                "Charitable giving might not increase over the next three years due to uncertainty about its impact and effectiveness.",
                "The uncertain impact and effectiveness of charitable giving could inhibit its increase in the next three years.",
                "Given the uncertainty around its impact, charitable giving may not see an increase in the next three years.",
                "It's possible that charitable giving won't increase over the next three years, partly due to uncertainties about its impact and effectiveness.",
                "The lack of clarity on the impact and effectiveness of charitable giving might impede any potential increase over the next three years.",
                "Uncertainty regarding the impact and effectiveness of charitable giving could hinder any potential increase over the next three years."
            ]
        ]
    },

    "publicTransport": {
        "label": "Public transportation is more cost-efficient than private cars.",
        "pro": [
            # PRO1 — No maintenance or fuel costs
            [
                "You don’t pay for petrol or repairs — those alone can eat half a car owner’s budget each year.",
                "No oil changes, no fuel costs, no surprise breakdowns — public transport saves money before you even leave the house.",
                "Owning a car bleeds money quietly. Buses don’t send you big repair bills.",
                "Once you ditch fuel and maintenance, the difference isn’t close — transit wins on running costs every time.",
                "Cars drain wallets slowly through insurance, tyres, and servicing; public transport just costs a swipe.",
                "You don’t just save on petrol — you skip the whole ecosystem of car ownership: rego, insurance, tyres, services, and constant upkeep. That’s where the real efficiency comes from."
            ],

            # PRO2 — Shared Infrastructure
            [
                "Public transport is built on shared infrastructure — one set of tracks, wires, and vehicles moving thousands of people at once. That’s built-in efficiency.",
                "When hundreds share the same rails and energy grid, the cost per passenger plummets compared to every driver maintaining their own car and road space.",
                "Buses and trains use collective infrastructure — a single route and vehicle serving many. Cars duplicate that cost thousands of times over.",
                "Efficient infrastructure means shared investment: one bridge or rail line supports thousands of trips instead of just a morning commute for one car.",
                "A road full of cars costs more to maintain than one bus line moving the same number of people. Shared infrastructure simply scales better.",
                "The economics are simple: shared public infrastructure spreads cost across users, while private cars multiply it for everyone."
            ],

            # PRO3 — Reduced Traffic Efficiency
            [
                "Reducing traffic directly boosts efficiency — fewer cars on the road means less wasted fuel and smoother flow for everyone.",
                "Traffic congestion is waste in motion — public transport cuts that by efficiently moving hundreds of people in one vehicle instead of a hundred cars.",
                "When public transport reduces traffic, it reduces costs across the entire system — from fuel prices to freight delivery times.",
                "Congestion drags down efficiency. Every bus or train that clears a lane saves space citywide.",
                "Traffic reduction isn’t just comfort — it’s more efficient. Less congestion means faster travel for all road users.",
                "Public transport is efficient precisely because it reduces congestion — fewer vehicles, less gridlock, and a faster network overall."
            ],

            # PRO4 — Environmental Overlap
            [
                "Environmental efficiency is economic efficiency — every litre of fuel saved cuts both emissions and national costs.",
                "Lower emissions mean lower spending on fuel, infrastructure, and health impacts. Cleaner transport literally pays for itself.",
                "Public transport aligns ecology with economy — fewer cars mean less pollution, less oil use, and smaller public costs overall.",
                "Reducing carbon output isn’t just good for the planet; it saves billions in healthcare and energy imports.",
                "When transport policies cut emissions, they also cut expenses — sustainability and cost-efficiency move in the same direction.",
                "Public transport proves that green systems are lean systems — less fuel burned, fewer emissions, lower costs for everyone."
            ],

            # PRO5 — Economic Accessibility
            [
                "Affordable public transport keeps people in the workforce — cheap mobility equals economic inclusion.",
                "When commuting costs drop, more people can access jobs, education, and services — that’s efficiency at the human level.",
                "Low-cost transit expands labour markets and reduces inequality — economic efficiency isn’t just about fuel, it’s about opportunity.",
                "Cars lock people out through high fixed costs. Public transport keeps the economy moving by keeping people mobile.",
                "Accessible, low-cost mobility strengthens the whole economy — every affordable trip supports productivity.",
                "Efficiency means participation: more workers, fewer barriers, smoother flow of labour and opportunity."
            ],

            # PRO6 — Public Investment Efficiency
            [
                "Each dollar invested in public transport yields multiple returns — higher ridership and smaller infrastructure bills.",
                "Roads, car parks, and fuel subsidies drain budgets; public transport delivers more mobility per taxpayer dollar.",
                "Public transport boosts public investment efficiency - one network serves thousands at a time.",
                "Public investment in mass transit multiplies efficiency: lower maintenance and better access per dollar spent.",
                "Car-centric infrastructure is costly to build and repair; trains and buses move more people for a fraction of that public spend.",
                "Investing in public transport stretches every dollar further — more trips, less upkeep, and bigger societal returns."
            ]
        ],
        "con": [
            # CON1 — Hidden time cost
            [
                "You might save dollars, but you lose hours — waiting, transferring, and walking are hidden costs nobody counts.",
                "Time is part of efficiency, and public transport burns it fast — long waits, slow routes, endless stops.",
                "A 20-minute drive can turn into a 90-minute ordeal by bus. That’s not efficiency; that’s opportunity cost.",
                "Every missed bus or slow transfer eats into your day — time is money, and this system wastes both.",
                "Public transport looks cheap until you factor in the hours of productivity it quietly drains.",
                "If efficiency means getting there faster and freer, the time tax of public transport flips the equation completely."
            ],

            # CON2 — Limited routes
            [
                "A system that doesn’t go where you live or work can’t be called efficient — it’s incomplete by design.",
                "Public transport’s value vanishes when you still have to pay for taxis, bikes, or rideshares to bridge the gaps.",
                "Each transfer or detour adds cost and fatigue — efficiency breaks down outside city centres.",
                "Sparse coverage means the ‘cheap’ option often doubles as the longest and most complex route.",
                "Efficiency depends on reach — and many suburbs simply fall off the map.",
                "A bus that doesn’t reach your destination isn’t cost-efficient transport; it’s partial mobility."
            ],

            # CON3 — Up-Front Taxes and Subsidies
            [
                "Public transport looks affordable because taxpayers quietly fund the rest — it’s a cost shift, not a cost cut.",
                "Low ticket prices mask high public spending — the bill still lands, just later and elsewhere.",
                "Drivers pay for their cars; everyone pays for the buses. That’s redistribution, not efficiency.",
                "If efficiency means getting value for what you personally pay, subsidies blur the math completely.",
                "The farebox covers only a fraction of what the system costs — the rest hides in taxes and budgets.",
                "Public transport’s price tag is partial truth; the full cost is spread across taxpayers, not passengers."
            ],

            # CON4 — Low reliability
            [
                "Efficiency collapses when reliability does — late trains and missed buses turn cheap trips into costly stress.",
                "A car might cost more upfront, but at least it leaves when you do. Reliability has economic value.",
                "Delays, cancellations, and strikes make public transport cheap only on good days — and rare ones.",
                "You can’t call something efficient if you can’t depend on it to run when needed.",
                "Every breakdown or service gap adds uncertainty — and uncertainty carries its own price.",
                "True efficiency means consistency. Public transport’s weakest point is exactly that."
            ],

            # CON5 — Occupancy assumption
            [
                "Transit efficiency depends on full buses and trains — empty seats turn savings into waste.",
                "When ridership dips, the cost per passenger soars. Efficiency evaporates without volume.",
                "An empty midnight bus still burns fuel, wages, and maintenance — zero efficiency in motion.",
                "High efficiency on paper assumes peak hours; real systems run half-empty much of the day.",
                "Low occupancy flips the equation — per-person costs rival or exceed small cars.",
                "Public transport’s math only works at scale. Without crowds, the model collapses."
            ],

            # CON6 — Operational Inefficiency
            [
                "Large public transport systems are often run like bureaucracies, not businesses — inefficiency is baked into the model.",
                "Idle staff, overlapping routes, and outdated schedules drive costs up while service quality stagnates.",
                "Efficiency isn’t just shared use; it’s how well resources are managed — and transit agencies often fail that test.",
                "Even full buses waste money if management wastes resources — efficiency depends on operation, not theory.",
                "Cars waste fuel; public systems waste budgets through poor coordination and slow reform.",
                "Calling transit ‘efficient’ assumes it’s run efficiently — many networks simply aren’t."
            ]
        ]
    },

    "leanCoal": {
        "label": "Investment in clean-coal technology will help the environment.",
        "pro": [
            # PRO1 — Reduces emissions from what we already use
            [
                "Coal plants already exist — cleaning their output now cuts emissions immediately, not someday.",
                "We still burn coal daily; making it cleaner is practical environmentalism, not denial.",
                "You can’t flip a global switch off coal overnight — cleaner combustion reduces the harm in the meantime.",
                "If the choice is dirty coal or cleaner coal, the environmental win is obvious.",
                "Incremental cuts in emissions from current plants still mean millions fewer tonnes of CO₂ each year.",
                "Real progress means reducing today’s damage while building tomorrow’s solutions. Investing in clean-coal technology does just that."
            ],

            # PRO2 — Realistic transition strategy
            [
                "Renewables aren’t ready to replace everything just yet — clean-coal tech buys time without stalling progress.",
                "Transition means bridge steps, not fantasy leaps — cleaner coal keeps the lights on sustainably.",
                "Pretending coal can vanish overnight ignores energy demand; upgrading it is the pragmatic route.",
                "Clean-coal tech helps close the gap between current needs and future green grids. It's a realistic transition strategy.",
                "A realistic transition keeps emissions falling *while* maintaining energy security. If we’re still using coal, we may as well use it responsibly — that’s what transition means.",
                "Clean-coal tech accepts reality — we still need power today. Making existing systems cleaner is better than waiting decades for perfect ones."
            ],

            # PRO3 — Captures carbon instead of releasing it
            [
                "Investing in clean-coal tech means fitting plants with carbon-capture systems that trap CO₂ before it ever reaches the air — a direct environmental win.",
                "Clean-coal investment funds the tech that captures carbon instead of releasing it, cutting emissions without shutting down power overnight.",
                "Carbon-capture upgrades let coal plants keep producing energy while preventing millions of tonnes of greenhouse gases from escaping — that’s measurable environmental impact.",
                "When we invest in clean-coal technology, we’re funding filters, scrubbers, and capture systems that stop pollution at the source.",
                "Supporting clean-coal tech means developing systems that lock carbon underground or reuse it — preventing it from warming the atmosphere.",
                "Clean-coal technology helps the environment by turning the biggest emitter into a controlled, cleaner energy source through carbon capture."
            ],

            # PRO4 — Protects jobs while cutting pollution
            [
                "Investing in clean-coal technology keeps coal communities working while cutting emissions from existing plants — a cleaner economy without mass layoffs.",
                "Clean-coal investment helps the environment and the workforce by modernising plants instead of shutting them down overnight.",
                "Upgrading coal facilities with clean-tech reduces pollution while protecting the jobs that depend on them — environmental progress with social stability.",
                "Investment in clean-coal research sustains regional economies, proving environmental action doesn’t have to mean economic collapse.",
                "Clean-coal projects show that emission cuts and employment can coexist — supporting both sustainability and livelihoods.",
                "Modernising, not abandoning, existing industries lets us cut carbon responsibly while keeping communities alive."
            ],

            # PRO5 — Bridge technology for developing countries
            [
                "Investing in clean-coal technology helps developing countries reduce emissions without losing access to affordable energy they still depend on.",
                "For nations that can’t yet afford full renewable grids, clean-coal investment provides a realistic middle path toward lower emissions.",
                "Clean-coal projects let emerging economies grow without repeating the West’s high-pollution industrial phase — a practical global bridge.",
                "Developing countries face a trade-off between power and pollution; clean-coal technology narrows that gap while renewables scale up.",
                "Investment in clean-coal research helps export cleaner energy standards worldwide, so growth in poorer regions doesn’t mean higher global emissions.",
                "A global transition needs inclusive tools — clean-coal technology gives developing nations a way to cut emissions now, not decades later."
            ],

            # PRO6 — Innovation drives improvement
            [
                "Investment in clean-coal technology drives innovation that makes all energy systems cleaner — from better filters to smarter carbon storage.",
                "Funding clean-coal R&D pushes breakthroughs in carbon capture, material science, and energy efficiency that directly benefit the environment.",
                "Clean-coal research develops the scrubbing and sensor technologies later adopted by renewable industries — innovation multiplies its impact.",
                "Innovation drives improvement — investing in clean-coal tech keeps engineers solving real emission problems instead of leaving outdated plants untouched.",
                "Environmental progress comes from constant innovation — every clean-coal upgrade improves capture rates, filtration, and storage methods that make the whole sector cleaner.",
                "Clean-coal research proves the principle that innovation drives improvement — when we fund new ideas, even old energy sources evolve toward sustainability."
            ]
        ],
        "con": [
            # CON1 — Greenwashing fossil fuels
            [
                "‘Clean coal’ is branding, not breakthrough — it sells the illusion of progress while emissions keep climbing.",
                "Labeling coal ‘clean’ greenwashes pollution into a PR strategy — it doesn’t make the fuel environmentally sound.",
                "Investing in ‘clean coal’ props up fossil fuels under a new name, disguising continuation as innovation.",
                "Calling coal technology ‘clean’ blurs the line between real environmental progress and marketing spin.",
                "The term exists to make burning coal sound responsible — it’s image management, not climate action.",
                "If solving pollution starts with rebranding the polluter, that’s not environmental policy — that’s greenwashing."
            ],

            # CON2 — Delays renewable transition
            [
                "Investing in ‘clean coal’ delays the shift to renewables — every dollar spent on coal tech is a dollar not funding wind or solar.",
                "Clean-coal projects keep old infrastructure alive, locking nations into decades more fossil-fuel dependency.",
                "Calling coal ‘transitional’ just postpones real change — progress means replacement, not refurbishment.",
                "Governments use clean-coal investment as political cover to slow down renewable expansion.",
                "Money spent cleaning coal could have built renewable grids — instead it props up a dying industry.",
                "The longer we fund coal ‘innovation’, the longer we delay genuine clean energy transformation."
            ],

            # CON3 — Still emits massive CO₂
            [
                "Even after upgrades, coal plants still pump millions of tonnes of CO₂ into the atmosphere.",
                "‘Cleaner’ doesn’t mean clean — emissions remain orders of magnitude above renewables.",
                "You can scrub the particulates, but not erase the carbon footprint.",
                "At best, clean coal is slightly less dirty — hardly the environmental revolution it’s sold as.",
                "Reducing 20% of emissions from a major polluter is progress on paper, disaster in practice.",
                "It’s like calling filtered cigarettes healthy — less harm doesn’t mean harmless."
            ],

            # CON4 — Economically unviable
            [
                "Clean-coal technology is economically unviable — the costs are enormous while the environmental benefits are marginal at best.",
                "Clean-coal plants routinely run billions over budget, making them one of the least cost-effective forms of energy investment.",
                "The economics simply don’t work: clean coal requires massive subsidies just to stay afloat, unlike genuinely clean energy sources.",
                "Even when technically feasible, clean-coal projects are financial black holes that deliver poor returns and minimal climate impact.",
                "Every major clean-coal initiative has struggled with spiralling costs, proving the model isn’t economically sustainable.",
                "Why pour money into an overpriced experiment when cheaper, cleaner, and more efficient alternatives already exist?"
            ],

            # CON5 — Waste and leakage risks
            [
                "Carbon storage sounds clean until it leaks — buried CO₂ can migrate, contaminate water, or escape entirely.",
                "We’re trading air pollution for underground uncertainty — stored carbon isn’t gone, it’s just hidden.",
                "No one can guarantee carbon stays sealed for centuries — one leak could undo decades of capture.",
                "Turning emissions into buried waste shifts the risk, not removes it — invisible danger isn’t cleaner.",
                "Carbon capture creates a new waste problem science hasn’t solved: what happens when containment fails?",
                "Real solutions eliminate emissions; clean-coal just buries them and hopes geology never cracks."
            ],

            # CON6 — Short-term politics, not long-term sustainability
            [
                "‘Clean coal’ is political theatre — a temporary headline that avoids real structural energy reform.",
                "Governments fund it to look green now while deferring the hard choices of renewable transition.",
                "It keeps coal politically alive under a new label, buying time for the status quo.",
                "Short-term optics win votes, long-term emissions still rise — that’s not sustainability, that’s spin.",
                "Clean-coal policy satisfies donors and industries, not environmental timelines or science.",
                "True sustainability builds new systems; clean-coal props up old ones for another election cycle."
            ]
        ]
    },

    "musicPain": {
        "label": "Listening to music can be an effective relief for chronic pain.",
        "pro": [
            # PRO1 — Distraction effect
            [
                "When you’re lost in a song, you stop tracking the pain — attention can only spotlight one thing at a time.",
                "Music gives the mind something else to do — rhythm, lyrics, melody — it steals focus away from discomfort.",
                "Pain demands attention; music competes for it. The more you listen, the less mental space pain gets.",
                "It’s hard to dwell on pain when your brain is busy following chords, words, and beats instead.",
                "Listening deeply pulls you into sound, not sensation — it replaces pain’s mental noise with musical structure.",
                "The relief feels real because it is: the brain literally rewires focus from what hurts to what engages."
            ],

            # PRO2 — Mood regulation
            [
                "Music helps regulate mood — it calms stress and anxiety, which are known to intensify pain signals.",
                "When music steadies your emotions, the brain’s threat response drops, and pain feels less severe.",
                "Pain and mood feed each other — regulating one helps the other. Music breaks that emotional loop.",
                "Chronic pain raises cortisol but relaxing music regulates it, directly reducing pain sensitivity.",
                "Listening to familiar or uplifting songs restores emotional balance, which the body translates as relief.",
                "By keeping your mood stable and stress in check, music helps the nervous system dial pain perception down."
            ],

            # PRO3 — Endorphin release
            [
                "Music can trigger endorphin release — the body’s own painkillers that blunt pain signals naturally.",
                "Upbeat rhythms and emotional engagement through music activate the same reward circuits that release endorphins during exercise.",
                "When music hits the pleasure centres, the brain floods with endorphins that dull pain perception and lift mood.",
                "Endorphins are nature’s opioids — and music is one of the few non-drug ways to spark them.",
                "Listening to music can raise endorphin levels, easing both tension and pain intensity.",
                "The science is chemical, not mystical — music activates endorphin pathways that genuinely reduce chronic pain sensitivity."
            ],

            # PRO4 — Improves sleep quality
            [
                "Soothing music helps people fall asleep faster and sleep deeper — and better sleep reduces chronic pain sensitivity.",
                "Sleep quality worsens with chronic pain; calming music counteracts that by improving sleep onset and duration.",
                "Listening to music before bed helps regulate circadian rhythms and support restorative sleep, which lowers pain levels.",
                "When you sleep better, the body repairs inflammation and resets pain pathways — music helps that process start.",
                "Slow-tempo music slows breathing and heart rate, promoting deeper sleep and lowering the next day’s pain perception.",
                "Pain feels worse when you’re sleep-deprived — music helps break that cycle by improving the quality and depth of sleep."
            ],

            # PRO5 — Emotional expression
            [
                "Music provides a safe channel for expressing emotions tied to pain — release reduces the brain’s perception of suffering.",
                "Chronic pain builds emotional tension; music helps discharge that pressure through sound and connection.",
                "Expressing sadness, anger, or fear through music lightens the emotional load that keeps pain intensity high.",
                "Music transforms emotion into expression, reducing the psychological stress that makes pain feel worse.",
                "Listening to music helps people express emotions associated with chronic pain, easing both distress and discomfort.",
                "Pain isolates; music reconnects emotion expression, turning silent suffering into something voiced and shared."
            ],

            # PRO6 — Accessible therapy
            [
                "Music is one of the few pain-relief tools that anyone can access — no cost, no equipment, no prescription.",
                "Headphones and a playlist can deliver relief where medication or therapy can’t — accessibility becomes treatment.",
                "For people without clinical support, music offers a free, portable form of pain management that still works.",
                "Accessibility drives impact — the more people who can use a therapy daily, the more consistent its benefits.",
                "It’s non-invasive and available anywhere — music is effective for chronic pain precisely because it’s so easy to use.",
                "Music therapy democratizes pain relief — anyone can harness its benefits without barriers."
            ]
        ],
        "con": [
            # CON1 — Temporary distraction, not real relief
            [
                "Music only diverts attention — once the song ends, the pain returns unchanged.",
                "Distraction isn’t the same as relief — music shifts focus, not the underlying pain signals.",
                "Pain perception pauses while you’re engaged, but the source and intensity stay the same.",
                "It’s a psychological timeout, not a physiological fix — the body still hurts underneath the melody.",
                "Temporary distraction shouldn’t be mistaken for treatment; music masks pain, it doesn’t modify it.",
                "When the playlist stops, the distraction fades — the pain never actually went anywhere."
            ],

            # CON2 — Placebo effect
            [
                "Music’s relief often reflects a placebo effect — expectation alone changes how pain is perceived.",
                "The comfort of music comes from anticipation, not acoustics — a textbook placebo response in action.",
                "Pain drops because belief triggers reward circuits, not because music alters the pain pathway itself.",
                "Studies show when patients don’t know music is meant as therapy, the ‘effect’ largely disappears — classic placebo pattern.",
                "The brain’s placebo mechanism is powerful — expectation releases endorphins that mimic real analgesia.",
                "In many cases, music’s pain relief is the placebo effect set to a soundtrack — faith doing the work, not frequency."
            ],

            # CON3 — Pain too strong for music
            [
                "Severe chronic pain overrides sensory distractions — music simply can’t compete with neurological intensity.",
                "Once pain becomes constant, it dominates the brain’s attention networks — no song can cut through that signal.",
                "Music offers some comfort, not control — severe pain outpaces what emotional modulation can achieve.",
                "The body’s pain pathways fire far stronger than the minimal soothing effect of rhythm or melody.",
                "For major nerve or inflammatory pain, music functions as background noise, not genuine relief.",
                "At high pain thresholds, the brain’s sensory gating collapses — even the most beautiful music can’t reach through."
            ],

            # CON4 — Depends on the person
            [
                "Music’s effect on pain is highly individual — what soothes one person can irritate another. There's no guarantee of relief for everyone.",
                "Pain relief through music depends on taste, personality, and context — there’s no universal response.",
                "It’s a subjective tool: only listeners who emotionally connect to music feel real benefit.",
                "For some, music relaxes; for others, it’s background noise. Pain relief can’t rely on personal preference.",
                "Therapeutic impact varies by genre, culture, and mood — the variability makes it unreliable as treatment.",
                "Music’s power depends entirely on the person hearing it — individual difference, not universal medicine."
            ],

            # CON5 — Emotional dependence
            [
                "Relying on music for pain relief can create emotional dependence — needing constant soothing just to cope.",
                "It replaces medical coping with emotional self-soothing — you end up reliant on feeling comforted, not actually recovering.",
                "Over time, music can become an emotional crutch — the brain links relief to playlists instead of real progress.",
                "Dependence on music for stability can make pain worse when the music stops — the comfort becomes part of the problem.",
                "It’s emotional dependence disguised as therapy: comfort that quietly reinforces avoidance and helplessness.",
                "When pain relief depends on an emotional fix, not treatment, you build reliance, not resilience."
            ],

            # CON6 — Sensory interference
            [
                "For many chronic pain sufferers, extra sensory input like music overwhelms rather than soothes — sound becomes stimulus, not relief.",
                "Pain often heightens sensory sensitivity, so even gentle music can backfire by adding noise to an already overloaded system.",
                "When the nervous system is hypersensitive, melody turns into interference — the sound amplifies stress instead of easing it.",
                "What’s calming for one person can trigger discomfort in another; for pain rooted in sensory overload, music just intensifies the signal.",
                "Sound therapy assumes stimulation heals, but for some pain conditions, less input — even silence — is the real comfort.",
                "Music isn’t universally soothing; for hypersensitive nervous systems, it becomes the very thing that keeps the pain circuits active."
            ]
        ]
    },

    "poorSleep": {
        "label": "Poor sleep is linked to Alzheimer’s.",
        "pro": [
            # PRO1 — Brain cleanup theory 
            [
                "Deep sleep clears beta-amyloid — the protein that clogs brains in Alzheimer’s. Poor sleep leaves it behind to build up.",
                "When deep sleep shortens, the brain’s cleaning cycle fails — amyloid accumulates, fueling Alzheimer’s risk.",
                "Sleep is the brain’s wash cycle against Alzheimer’s — skip it, and toxic waste like amyloid piles up.",
                "Disrupted sleep blocks the glymphatic system from flushing Alzheimer’s-linked proteins like beta-amyloid out of the brain.",
                "Poor sleep isn’t harmless fatigue; it lets Alzheimer’s-related toxins like beta-amyloid stay lodged in neural tissue.",
                "The brain’s nightly cleanup depends on solid deep sleep — without it, Alzheimer’s-related proteins like beta-amyloid accumulate unchecked."
            ],

            # PRO2 — Cognitive decline data (longitudinal focus)
            [
                "Longitudinal studies that track people for years keep showing it: those with chronic sleep problems are more likely to decline cognitively over time.",
                "Follow-up research on older adults finds that poor sleepers are the ones whose memory and attention fade fastest across the study period.",
                "Decade-long longitudinal studies link midlife insomnia and short sleep with steeper declines on cognitive tests later in life.",
                "When researchers follow the same people over multiple waves, sleep disturbance consistently predicts who ends up with mild cognitive impairment.",
                "Longitudinal data shows that chronic sleep problems today often turn into measurable cognitive loss decades down the line.",
                "Across long-term population studies, disrupted sleep keeps emerging as an early marker of the Alzheimer’s trajectory."
            ],

            # PRO3 — REM disruption
            [
                "Alzheimer’s undermines memory networks — and REM sleep is when those networks strengthen. Disrupt REM and you chip away at the brain’s repair cycle.",
                "Studies show that fragmented REM sleep predicts earlier memory decline, mirroring the pattern seen in Alzheimer’s.",
                "It’s not just sleep duration that matters but structure: losing REM time is tied to poorer cognitive scores and faster decline.",
                "Interrupted REM cycles mean the brain never finishes consolidating the day’s experiences, gradually overloading memory systems over decades.",
                "People with less REM sleep show more Alzheimer’s biomarkers like beta-amyloid buildup and tau changes — that’s not random.",
                "The chain makes sense: reduced REM → weaker memory consolidation → more neural stress → higher risk of Alzheimer’s over time."
            ],

            # PRO4 — Inflammation link
            [
                "Chronic bad sleep raises inflammation and oxidative stress — both known contributors to neurodegeneration.",
                "When you sleep poorly, inflammatory markers stay high, and chronic inflammation is tied to Alzheimer’s progression.",
                "Poor sleep fuels systemic inflammation, which in turn accelerates brain ageing and vulnerability to Alzheimer’s pathology.",
                "Inflammation is one of the bridges between lifestyle and dementia, and sleep loss is a reliable way to raise it.",
                "Short sleep plus inflammation is a bad combo for the ageing brain — it increases vulnerability to Alzheimer’s processes.",
                "So the story isn’t just ‘tired’ — it’s ‘tired → inflamed → more susceptible to neurodegenerative change.’"
            ],

            # PRO5 — Genetic susceptibility interaction
            [
                "People with Alzheimer’s risk genes (like APOE-ε4) are especially vulnerable to the effects of poor sleep.",
                "Poor sleep can magnify the effect of Alzheimer’s genes — APOE carriers who sleep badly show more amyloid buildup.",
                "Genes load the gun, but lifestyle pulls the trigger: for people with APOE-ε4, chronic bad sleep fires it sooner.",
                "Sleep loss alters gene expression tied to inflammation and amyloid processing — that’s how it interacts with inherited risk.",
                "Even among people with the same Alzheimer’s genes, those who sleep well show fewer biological markers of disease progression.",
                "Genetics set the baseline risk, but sleep quality decides how strongly those risk genes actually express themselves."
            ],

            # PRO6 — Circadian rhythm disruption
            [
                "Irregular sleep throws off your body’s circadian rhythm — and that internal clock controls when the brain clears out waste. Mess up the timing, and the cleanup fails.",
                "It’s not just sleep length that matters; the brain’s waste-flush system runs on a schedule. Disturb your circadian rhythm too often and Alzheimer’s risk goes up.",
                "When your circadian rhythm is out of sync, the brain’s ‘night crew’ for repairs and detox can’t do its job properly.",
                "Staying up late, changing bedtimes, or working night shifts confuses the brain’s timing system — the result is poorer repair and more buildup of Alzheimer’s-related proteins.",
                "The body clock runs the schedule for brain maintenance. Constantly jet-lagging yourself throws that schedule off, which scientists link to higher dementia risk.",
                "Circadian disruption impairs the brain’s ability to clear waste - when the timing is off, Alzheimer’s-related toxins accumulate more easily."
            ]
        ],
        "con": [
            # CON1 — Measurement doubt
            [
                "Half these studies rely on people guessing how well they slept — that’s not exactly hard science.",
                "‘Sleep quality’ usually means ticking a box on a survey. People can’t even remember what they had for lunch, let alone how deep their REM was.",
                "Most of the data from these studies is self-reported. If the measurement’s that fuzzy, the conclusions will be too.",
                "Fitbits and phone apps aren’t lab-grade tools — calling that ‘objective sleep data’ is a stretch.",
                "Researchers keep finding ‘links’ between bad sleep and Alzheimer’s, but when the sleep measure’s just a questionnaire, how solid is that link really?",
                "Before panicking about Alzheimer’s, maybe check whether the study actually measured sleep — or just asked people how tired they felt."
            ],

            # CON2 — Normal ageing
            [
                "Sleep naturally gets lighter and shorter with age — if that alone caused Alzheimer’s, ageing itself would guarantee dementia.",
                "Older adults wake more, dream less, and go to bed earlier — that’s biology, not pathology.",
                "You can’t pathologise every age-related sleep change and call it ‘Alzheimer’s risk.’",
                "Reduced deep sleep is part of getting older, the same way slower reaction time is.",
                "Plenty of older people have fragmented sleep for years without sliding into Alzheimer’s.",
                "Sometimes it’s just normal ageing sleep, not a sign of neurodegeneration."
            ],

            # CON3 — Stress connection
            [
                "Chronic stress wrecks sleep and memory — it’s stress doing the damage, not sleep loss alone.",
                "Work pressure, anxiety, burnout — they all trash your sleep and focus. Blaming sleep alone misses the real culprit.",
                "If you’re constantly tense, your body never powers down. That long-term stress does way more damage than a few short nights.",
                "Fix the stress and both the sleep and memory usually bounce back — that says stress is the root, sleep the symptom.",
                "Bad sleep might just be the warning light for chronic stress, not the engine driving Alzheimer’s.",
                "Headlines love the sleep angle, but most of what looks like ‘sleep-caused dementia’ could just be what life under pressure does to the brain."
            ],

            # CON4 — Individual differences
            [
                "Some lifelong short sleepers stay mentally sharp into their 70s and 80s — genetics and lifestyle can buffer poor sleep.",
                "Sleep need isn’t identical for everyone — what’s ‘poor’ for one person is ‘normal’ for another.",
                "There are healthy 5-hour sleepers who never show Alzheimer’s signs — so sleep can’t be the whole explanation.",
                "Physical activity, diet, education, and genes often outweigh sleep in predicting who gets dementia.",
                "Sleep is one risk factor among many — treating it like the main villain oversells its role.",
                "Real-world ageing shows big variation: bad sleepers with good brains and good sleepers who still get Alzheimer’s."
            ],

            # CON5 — Brain wear and tear
            [
                "Alzheimer’s isn’t caused by bad nights — it’s decades of microscopic damage that sleep has nothing to do with.",
                "The disease builds from general brain wear and tear like neuron loss — not from how many hours you snooze.",
                "Brains break down from biology, not bedtime. You can’t ‘sleep yourself’ into or out of Alzheimer’s.",
                "People get dementia after a lifetime of cellular stress, not after a few rough years of bad rest.",
                "Even perfect sleepers develop Alzheimer’s — because the driver is degeneration, not deprivation.",
                "It’s an ageing disease due to a lifetime of neural wear and tear, not a sleep disorder. Blaming bedtime habits misses the whole point."
            ],

            # CON6 — Timescale mismatch
            [
                "Alzheimer’s develops over decades — most sleep studies last a few months. You can’t connect a weekend habit to a 30-year disease.",
                "Short studies can’t prove long-term causes. Bad sleep today doesn’t mean dementia in 2045.",
                "Tracking people for a year and claiming it explains a lifetime disease is a massive leap.",
                "The timelines don’t line up: Alzheimer’s creeps in over decades, while ‘poor sleep’ is measured in surveys and Fitbits over weeks.",
                "Until someone tracks sleep quality and brain scans across a whole lifespan, the link is just speculation.",
                "You can’t build a 30-year disease story out of 6-month sleep data — the math doesn’t work."
            ]
        ]
    },

    "workFromHome": {
        "label": "Working from home is more productive than in the workplace.",
        "pro": [
            # PRO1 — Fewer interruptions
            [
                "Working from home means fewer interruptions from colleagues, allowing for increased focus and productivity.",
                "The lack of office interruptions while working from home leads to higher levels of focused work.",
                "Without the constant office noise and interruption, employees working from home experience improved concentration and performance.",
                "Fewer distractions at home enable employees to devote more time and energy to their work tasks.",
                "By eliminating workplace interruptions, working from home enhances concentration and output.",
                "Quieter home environments reduce context-switching, letting people stay in flow for longer stretches."
            ],

            # PRO2 — Comfort of the home environment
            [
                "Working from home allows for a comfortable environment, leading to improved focus and better performance. No need to worry about uncomfortable office chairs!",
                "A comfortable environment at home can enhance focus and productivity, making remote work more efficient than in-office work.",
                "When working from home, the comfort of one's own environment can result in better performance and increased efficiency. Embrace remote work!",
                "The familiar and comfortable surroundings at home can contribute to higher levels of productivity while working remotely.",
                "In a comfortable home environment, employees are likely to be more focused and productive compared to the distractions of an office setting. Enjoy the freedom of personal space!",
                "The comfort of one's own environment can lead to increased productivity while working from home. Say goodbye to distracting workplace noise!"
            ],

            # PRO3 — Less office politics
            [
                "Remote work reduces office politics, allowing employees to concentrate solely on their tasks rather than workplace dynamics. This leads to increased productivity.",
                "By eliminating office politics, remote work fosters an environment where employees can be more productive and focused on their work.",
                "Remote work's reduction of office politics creates an atmosphere that promotes heightened concentration and task completion.",
                "Without the influence of office politics, remote workers have the opportunity to enhance their productivity and overall job performance.",
                "With less office politics, remote workers can focus on their tasks without the distractions commonly found in a traditional workplace environment.",
                "The absence of office politics in remote work environments enables employees to dedicate their full attention to their tasks, resulting in higher productivity."
            ],

            # PRO4 — No commute
            [
                "Working from home allows employees to focus on their tasks without wasting time on commuting.",
                "Without the hassle of commuting, employees working from home can invest that time in delivering high-quality work.",
                "No commute time means more time for actual work, leading to higher productivity while working from home.",
                "Eliminating the need to commute enables employees to dedicate more time and energy to their work at home.",
                "Without the daily commute, remote workers can use that extra time for productive tasks, resulting in increased efficiency.",
                "The absence of a daily commute gives remote workers additional hours to concentrate on their job responsibilities."
            ],

            # PRO5 — Flexible scheduling
            [
                "Having a flexible work schedule allows employees to structure their day in a way that maximises productivity.",
                "When given flexibility in their work schedule, employees experience reduced stress and increased focus on deliverables.",
                "A flexible work schedule means individuals can prioritise tasks based on their energy levels, leading to better output.",
                "Flexibility in work schedules empowers workers to attend to personal matters without compromising work quality.",
                "By having a flexible work schedule, employees can adapt their hours to times when they are most alert and focused.",
                "A flexible work schedule enables people to avoid rush hour commutes, giving them more time for productive tasks."
            ],

            # PRO6 — Personalised workspace
            [
                "A personalised workspace at home allows for minimal distractions and maximum focus, leading to increased productivity.",
                "Working from a personalised home workspace can lead to better task organisation and efficiency compared to a shared office environment.",
                "With a personalised workspace at home, employees can tailor their environment to their needs, resulting in heightened concentration and output.",
                "The ability to create a customised work area at home promotes a sense of ownership and comfort, contributing to higher levels of productivity.",
                "Having a personalised workspace at home fosters an atmosphere conducive to deep work and meaningful accomplishments.",
                "Personalised home workspaces allow individuals to curate an environment that enhances their focus and energy, boosting productivity."
            ]
        ],
        "con": [
            # CON1 — More home distractions
            [
                "The presence of more distractions at home can make working from home less productive. It's harder to focus on tasks with so many interruptions.",
                "More distractions at home can lead to lower productivity when working remotely. Minimising interruptions is key for staying focused.",
                "Working from home may be less productive due to the prevalence of distractions in the household environment. Establishing a designated workspace can help mitigate these interruptions.",
                "The abundance of distractions at home could result in decreased productivity while working remotely. Creating an interruption-free workspace is essential for maintaining focus.",
                "When working from home, there are often more distractions which can impact productivity. It's important to create a dedicated workspace to minimise interruptions.",
                "One downside of working from home is the increased presence of distractions, which can hinder productivity. Finding ways to minimise interruptions is crucial for success."
            ],

            # CON2 — Collaboration/communication friction
            [
                "Without the ability to easily chat with colleagues in person, remote workers may face more obstacles when trying to collaborate on projects.",
                "Remote work can limit the exchange of ideas and hinder the flow of communication, potentially impacting overall productivity levels.",
                "Less collaboration and communication with colleagues while working remotely could diminish the sense of unity within a team, affecting overall job performance.",
                "Working from home means less opportunity for impromptu brainstorming sessions and casual discussions that often lead to innovative ideas.",
                "Being physically separated from colleagues can result in delays in decision-making processes, affecting work efficiency for remote employees.",
                "The lack of spontaneous conversations and quick catch-ups with coworkers can lead to a decrease in communication and teamwork among remote workers."
            ],

            # CON3 — Lack of structure
            [
                "Without a structured work routine, it can be challenging to stay focused and productive while working from home.",
                "One of the challenges of working from home is maintaining a structured work routine, which can impact overall productivity levels.",
                "The lack of a set schedule and environment at home can make it harder to stay on task and be productive.",
                "When there's no structured work routine, productivity may suffer, especially for those working from home.",
                "Difficulty in maintaining a structured work routine at home may lead to decreased productivity compared to the workplace environment.",
                "A key factor affecting productivity when working from home is the difficulty in maintaining a structured work routine."
            ],

            # CON4 — Blurred work–life boundaries
            [
                "The lack of separation between work and personal life can make it difficult to stay focused while working from home, leading to diminished productivity.",
                "Without a clear boundary between work and personal life, it's easy to feel overwhelmed and less productive when working from home.",
                "When there's no physical separation between work and personal space, it's challenging to maintain productivity levels while working from home.",
                "Lack of separation between work and personal life can lead to distractions that impact productivity when working from home.",
                "Working from home blurs the line between work time and personal time, making it harder to maintain productivity throughout the day.",
                "The lack of distinction between workspace and relaxation space at home can diminish overall productivity while working remotely."
            ],

            # CON5 — Limited equipment/resources
            [
                "Without access to office equipment and resources, some individuals may find it challenging to maintain the same level of productivity while working from home.",
                "Limited access to necessary tools and equipment can hinder the efficiency of remote work for those who heavily rely on such resources in their workplace.",
                "For many professionals, the lack of access to office resources and equipment at home could result in decreased productivity when compared to the workplace environment.",
                "The absence of workplace resources and equipment at home may lead to a decline in productivity for individuals who depend on these tools for their daily tasks.",
                "Working remotely without access to essential office resources and equipment might pose challenges for some individuals, impacting their overall productivity levels.",
                "Limited access to necessary tools and equipment commonly found in the workplace could impede the productivity of remote workers who heavily rely on these resources."
            ],

            # CON6 — Motivation/focus dips
            [
                "The potential for decreased motivation and focus when working from home may lead to lower productivity levels for remote workers.",
                "Working from home could result in decreased motivation and focus, impacting overall productivity.",
                "Decreased motivation and focus while working from home may hinder productivity levels for employees.",
                "Remote work may lead to decreased motivation and focus, impacting overall productivity levels.",
                "The potential for decreased motivation and focus while working from home could impact overall productivity for remote employees.",
                "Employees working from home might experience decreased motivation and focus, affecting their productivity."
            ]
        ]
    },

    "capitalPunishment": {
        "label": "Capital punishment should be eliminated worldwide.",
        "pro": [
            # PRO1 — Risk of executing the innocent
            [
                "No justice system is flawless — one wrongful execution isn’t punishment, it’s state-sponsored murder.",
                "Every DNA exoneration proves it: the system makes mistakes, and the death penalty turns them into corpses.",
                "If we can free the wrongly convicted, we have no right to use a punishment that can’t be undone.",
                "Courts can overturn verdicts, but not graves — execution erases any chance to make things right.",
                "A fair system should err on the side of life; the death penalty gambles with innocence and loses forever.",
                "Justice can correct prison sentences — it can’t resurrect the executed."
            ],

            # PRO2 — Human rights principle
            [
                "The death penalty violates the most basic human right — the right to life.",
                "Human rights are universal and unconditional; they don’t disappear when someone commits a crime.",
                "Executing people strips them of the very dignity that human rights are meant to protect.",
                "If the right to life is fundamental, then no state can claim justice by taking it away.",
                "A justice system built on human rights must never treat life as something the state can revoke.",
                "The death penalty is a violation of the right to life, and no government should have the power to take that away."
            ],

            # PRO3 — No proven deterrent
            [
                "The death penalty fails as a deterrent — murder rates are often lower in countries that abolished it.",
                "Deterrence is a myth — people don’t weigh execution when acting out of rage or desperation.",
                "There’s no proven deterrent effect — research shows certainty of arrest matters more than severity of punishment.",
                "If execution truly deterred crime, abolition would cause homicide spikes — yet the data shows the opposite.",
                "Deterrence theory breaks down in real life — most killings are impulsive, not calculated responses to law.",
                "After decades of study, the evidence is consistent: the death penalty does not deter crime."
            ],

            # PRO4 —Irreversible punishment in a flawed system
            [
                "The death penalty is irreversible — and no justice system is flawless enough to deserve that power.",
                "An irreversible punishment in an imperfect justice system guarantees irreversible injustice.",
                "When trials depend on a flawed justice system, the death penalty becomes a lottery, not justice.",
                "A system that routinely gets lesser verdicts wrong has no business handing out irreversible ones.",
                "You can’t fix systemic bias with an execution — permanent penalties don’t belong in imperfect courts.",
                "Until the justice system is perfect, an irreversible sentence will always risk irreversible error."
            ],

            # PRO5 — Rehabilitation over retribution
            [
                "Justice should prioritise rehabilitation over retribution — execution ends any chance of reform or change.",
                "If the goal of justice is reform, not revenge, then rehabilitation must take precedence over retribution.",
                "A justice system focused on rehabilitation looks forward; execution traps it in the past.",
                "If punishment is meant to reduce harm, then rehabilitation achieves it better than retribution ever can.",
                "Rehabilitation gives offenders a path to remorse and restitution — retribution only ends a life.",
                "A society built on rehabilitation proves it believes people can change; a system built on retribution proves it doesn’t."
            ],

            # PRO6 — Moral progress
            [
                "Ending the death penalty is a marker of moral progress — proof that justice has evolved beyond revenge.",
                "Abolition shows a society has matured past eye-for-eye justice toward human rights and compassion.",
                "Moral progress means retiring old cruelties once seen as normal — the death penalty is history.",
                "True civilisation advances by limiting state violence, not perfecting it.",
                "Each generation’s moral progress is judged by how it treats the powerless — even those condemned.",
                "One day we’ll look back on executions the way we now look at torture or public hangings — as relics of a less evolved time."
            ]
        ],
        "con": [
            # CON1 — Justice for victims
            [
                "Justice for victims means matching the punishment to the crime — for some murders, only death feels proportionate.",
                "Victims’ families often see the death penalty as the only punishment that recognises the full weight of their loss.",
                "True justice must speak for the victims who no longer can — capital punishment does that symbolically and decisively.",
                "When justice ignores the scale of suffering, victims’ families feel the system values killers more than the killed.",
                "For some crimes, life without parole feels like leniency — justice for victims demands the ultimate accountability.",
                "Abolishing the death penalty can seem like forgetting the victims — justice must centre their suffering, not erase it."
            ],

            # CON2 — Ultimate deterrent
            [
                "The death penalty serves as the ultimate deterrent — the fear of execution stops some crimes before they happen.",
                "Even a small deterrent effect matters; if execution prevents one murder, it’s justified.",
                "Deterrence works through fear — the ultimate penalty sends the clearest message possible.",
                "Without the death penalty, the system loses its strongest deterrent signal against the worst crimes.",
                "Criminals weigh risks; the possibility of execution adds a cost no other sentence can match.",
                "Abolishing the death penalty removes the one deterrent severe enough to make would-be killers think twice."
            ],

            # CON3 — Economic practicality
            [
                "The death penalty can be the more practical option — life sentences keep taxpayers footing the bill for decades.",
                "Long-term incarceration means lifetime costs: housing, food, healthcare, and security, all paid by the public.",
                "Keeping dangerous inmates alive for fifty years drains resources that could fund schools, hospitals, and prevention.",
                "Justice isn’t free — every lifelong prisoner means fewer dollars for victims’ support and community safety.",
                "If the choice is between endless upkeep or a final sentence, economic realism says the ledger matters.",
                "Fiscal responsibility counts too — permanent imprisonment isn’t just moral, it’s massively expensive."
            ],

            # CON4 — Cultural sovereignty
            [
                "Abolishing the death penalty worldwide undermines national sovereignty — justice should reflect each society’s values.",
                "Every culture defines justice differently; no global authority should dictate one moral code for all.",
                "Legal sovereignty means nations decide their own punishments — not foreign governments or NGOs.",
                "A universal ban on execution imposes Western norms on societies with different histories, faiths, and laws.",
                "Criminal justice belongs to the people who live under it — not to international courts or activists abroad.",
                "Respecting cultural sovereignty means accepting that some nations see capital punishment as justice, not cruelty."
            ],

            # CON5 — Moral accountability
            [
                "Moral accountability means facing the full consequences of your actions — for the worst crimes, that consequence is death.",
                "Some acts are so evil that the offender forfeits their right to live — mercy shouldn’t erase moral responsibility.",
                "True justice demands moral balance: if you deliberately take a life, you accept the risk of losing your own.",
                "Capital punishment enforces the principle of moral accountability — actions have ultimate consequences.",
                "Spare every killer and you blur the line between guilt and innocence; moral accountability requires distinction.",
                "A justice system without ultimate consequences risks teaching that even the worst crimes carry no real moral weight."
            ],

            # CON6 — Public safety
            [
                "The death penalty serves public safety by permanently removing individuals who have proven themselves a lethal danger to others.",
                "Public safety means more than incarceration — it means ensuring those capable of extreme violence can never threaten anyone again.",
                "A government’s first duty is to protect its citizens — the death penalty fulfils that duty when rehabilitation is impossible and risk is certain.",
                "Public safety isn’t about vengeance, it’s about prevention — removing those who have shown they will kill again is the ultimate safeguard for the innocent.",
                "The death penalty is a necessary tool for ensuring public safety in a world where some individuals are beyond rehabilitation.",
                "Ultimately, the death penalty is about protecting society from those who pose an ongoing threat."
            ]
        ]
    },

    "ukraineRussia": {
        "label": "Ukraine should cede territory to end its war with Russia.",
        "pro": [
            # PRO1 — Prevent further loss of life
            [
                "To prevent further loss of life, it is crucial for Ukraine to consider ceding territory in order to bring an end to the conflict with Russia.",
                "The priority should be preventing further loss of life, which necessitates Ukraine's serious consideration of ceding territory to halt the conflict with Russia.",
                "Ukraine's paramount concern should be preventing further loss of life, leading to serious consideration of ceding territory as a resolution to the conflict with Russia.",
                "The primary focus should be on preventing further loss of life, compelling Ukraine to seriously contemplate ceding territory as a way to end the conflict with Russia.",
                "To prevent further loss of life, it is imperative for Ukraine to give serious thought to ceding territory in order to settle the conflict with Russia.",
                "In order to prevent further loss of life, Ukraine must seriously weigh the option of ceding territory as a means to resolve the conflict with Russia."
            ],

            # PRO2 — Economic recovery
            [
                "Ceding territory could lead to economic recovery and development in Ukraine, benefiting its people and rebuilding infrastructure.",
                "By ceding territory, Ukraine can focus on economic recovery and development, improving the lives of its citizens.",
                "In pursuit of economic recovery and development, Ukraine may consider ceding territory as a strategic move towards progress.",
                "Ukraine ceding territory could be a step towards economic recovery and development, bringing hope to its people for a better future.",
                "The act of ceding territory could pave the way for economic recovery and development in Ukraine, creating opportunities for growth.",
                "Ceding territory by Ukraine has the potential to kickstart economic recovery and development efforts, offering new possibilities for growth."
            ],

            # PRO3 — Improved diplomatic relations
            [
                "Ceding territory to Russia could lead to improved diplomatic relations, reducing tensions and promoting stability in the region.",
                "The act of ceding territory could lay the groundwork for rebuilding trust and fostering closer economic ties with Russia.",
                "Opting to cede territory can be a strategic move for Ukraine towards initiating diplomacy and improving relations with Russia.",
                "By ceding territory, Ukraine may open the door for constructive dialogue with Russia, potentially fostering peaceful coexistence.",
                "Ukraine's willingness to cede territory could signal a commitment to seeking mutually beneficial solutions with Russia, promoting cooperation.",
                "Through ceding territory, Ukraine might create an opportunity for peaceful negotiations with Russia, contributing to regional stability."
            ],

            # PRO4 — Redirect resources to domestic needs
            [
                "By ceding territory, Ukraine can redirect funds from military spending to invest in domestic needs like education and healthcare.",
                "Reduced military spending and budget allocation after ceding territory would allow Ukraine to prioritise investment in domestic sectors such as education and healthcare.",
                "Ceding territory could enable Ukraine to reallocate resources from military spending towards much-needed domestic investments in areas like education and healthcare.",
                "With reduced military expenditure post-territory cession, Ukraine can focus on bolstering domestic priorities such as education and healthcare.",
                "Ukraine's reduced military spending and budget allocation following territory cession could pave the way for increased investment in crucial domestic sectors like education and healthcare.",
                "The reallocation of funds from military expenditure, post-territory cession, could empower Ukraine to address pressing domestic needs including education and healthcare."
            ],

            # PRO5 — Path to lasting peace and stability
            [
                "In pursuit of lasting peace, Ukraine may have to make tough decisions. Ceding territory could be a step towards ending the war and bringing stability to the region.",
                "Ceding territory may be a difficult decision for Ukraine, but it could lead to lasting peace and stability in the region.",
                "In the pursuit of peace and stability, Ukraine should explore the option of ceding territory to bring an end to the conflict with Russia.",
                "For Ukraine, prioritising peace and stability through territorial concessions could pave the way for a more secure future.",
                "The path to lasting peace and stability in Ukraine may involve tough choices such as ceding territory for the greater good of the nation.",
                "By considering territorial concessions, Ukraine demonstrates its commitment to achieving long-term peace and stability within its borders."
            ],

            # PRO6 — Gain international support
            [
                "By ceding territory, Ukraine can gain international support and recognition, strengthening its position in diplomatic circles.",
                "International backing is crucial for Ukraine's diplomatic efforts, which can be achieved through ceding territory to end the war with Russia.",
                "Ukraine's move to cede territory can lead to increased international support and recognition, bolstering its standing on the global stage.",
                "The path to obtaining international support and recognition for Ukraine involves ceding territory as a means to end the conflict with Russia.",
                "Ceding territory would pave the way for Ukraine to secure vital international support and recognition in resolving the conflict with Russia.",
                "In pursuit of international backing, Ukraine can strategically use territorial concessions to garner support and recognition on a global scale."
            ]
        ],
        "con": [
            # CON1 — Preserve national sovereignty
            [
                "Ukraine should not cede territory to end its war with Russia because preserving national sovereignty is essential for the country's future.",
                "Preserving national sovereignty is a fundamental principle that Ukraine must uphold, which is why it should not cede territory to end its war with Russia.",
                "In the conflict with Russia, Ukraine's stance on not ceding territory underscores the unwavering commitment to preserving national sovereignty and independence.",
                "By refusing to cede territory, Ukraine demonstrates its commitment to preserving national sovereignty and self-determination in the face of Russian aggression.",
                "The decision of Ukraine not to cede territory in the war with Russia reflects the strong determination to preserve national sovereignty at all costs.",
                "It's important for Ukraine to stand firm and not cede territory to end its war with Russia, as preserving national sovereignty is non-negotiable."
            ],

            # CON2 — Prevent further Russian aggression
            [
                "Ukraine should not cede territory to end its war with Russia because it would only embolden further Russian aggression and destabilise the region even more.",
                "By standing firm against ceding territory, Ukraine sends a clear message to Russia that further aggression will not be tolerated.",
                "Ceding territory to end the war with Russia would set a dangerous precedent and encourage more aggressive actions from Russia in the future.",
                "Ukraine must resist ceding territory to prevent further Russian aggression and protect its sovereignty.",
                "The international community must support Ukraine in preventing further Russian aggression by rejecting any calls for ceding territory.",
                "Preventing further Russian aggression is crucial for Ukraine's long-term security and stability, which is why ceding territory is not a viable option."
            ],

            # CON3 — Uphold international law
            [
                "Ukraine must stand firm in upholding international law and resist the pressure to cede territory to Russia.",
                "In the face of Russian pressure, not ceding territory is essential for Ukraine's commitment to upholding international law.",
                "Upholding international law is non-negotiable for Ukraine as it defends its territory against Russia.",
                "By upholding international law, Ukraine is sending a strong message against territorial aggression from Russia.",
                "Upholding international law is crucial for Ukraine to defend itself against unlawful territorial demands from Russia.",
                "Territorial concessions would set a dangerous precedent, making it imperative for Ukraine to uphold international law in resisting Russian demands."
            ],

            # CON4 — Protect citizens’ rights and safety
            [
                "Ukraine should prioritise protecting the rights of its citizens by refusing to cede any territory to Russia, safeguarding their safety and freedom.",
                "Protecting the rights of Ukrainian citizens is crucial, and Ukraine must not give in to ceding territory to Russia for the sake of their well-being.",
                "By standing firm on not ceding territory to Russia, Ukraine demonstrates its commitment to protecting the rights of its citizens and ensuring their safety.",
                "The protection of Ukrainian citizens' rights should be Ukraine's top priority, which means not agreeing to cede any territory to Russia for their security and freedom.",
                "Safeguarding the rights of Ukrainian citizens is non-negotiable, making it imperative for Ukraine to reject any territorial concessions to Russia.",
                "Refusing to cede territory to Russia is essential for upholding the rights and safety of Ukrainian citizens within their own country."
            ],

            # CON5 — Maintain territorial integrity
            [
                "Ukraine's sovereignty and stability depend on maintaining its territorial integrity, not ceding to Russian pressure.",
                "Maintaining territorial integrity is crucial for Ukraine's security and national identity, refusing to cede territory is a necessary stance.",
                "Ceding territory to Russia would jeopardise Ukraine's sovereignty and stability, making it imperative to maintain territorial integrity.",
                "Ukraine must stand firm in maintaining its territorial integrity for the sake of national security and stability, resisting Russian demands is vital.",
                "Refusing to cede territory is essential for Ukraine's long-term stability and resilience, safeguarding its territorial integrity is non-negotiable.",
                "The importance of maintaining Ukraine's territorial integrity cannot be overstated; it is fundamental for the nation's security and sovereignty."
            ],

            # CON6 — Avoid setting a dangerous precedent
            [
                "Ukraine should not cede territory to end its war with Russia. Giving in would only set a dangerous precedent, emboldening other aggressive nations to pursue similar actions against sovereign states.",
                "Ceding territory to Russia would establish a dangerous precedent, potentially encouraging other aggressive nations to follow suit and undermine the sovereignty of independent states.",
                "It's crucial for Ukraine to stand firm and avoid ceding territory to Russia, as doing so could create a perilous precedent that may embolden other aggressive nations to violate the sovereignty of independent states.",
                "The refusal of Ukraine to cede territory is vital in order to prevent setting a perilous precedent that could incentivize other hostile nations to infringe upon the territorial integrity of sovereign states.",
                "By refusing to cede territory, Ukraine is taking a stand against setting a dangerous precedent that could prompt other belligerent nations to disregard the sovereignty of independent states.",
                "Avoiding ceding territory is essential for Ukraine as it prevents the establishment of a hazardous precedent that might encourage other aggressive nations to infringe upon the territorial integrity of sovereign states."
            ]
        ]
    },

    "pandemicTolerant": {
        "label": "People who have experienced a pandemic are likely to be more tolerant towards others.",
        "pro": [
            # PRO1 — Shared hardship builds empathy
            [
                "Going through the same crisis changes people — when everyone’s struggling, it’s easier to be patient and less judgmental with others.",
                "After seeing whole communities share in the same struggle, it’s hard not to feel empathy — we’ve all been the person just trying to cope.",
                "Living through shared loss — jobs, routines, loved ones — makes you realise how fragile life is and how much kindness matters.",
                "Once you’ve seen the world stop and everyone around you hurting in some way, it’s hard to go back to thinking only about yourself.",
                "Shared hardship humanises people you used to ignore — suddenly, everyone’s fears and frustrations feel familiar.",
                "A global crisis reveals our common humanity; you start to see others not as strangers, but as fellow travelers in a shared journey."
            ],

            # PRO2 — Global perspective
            [
                "The pandemic gave people a global perspective — a reminder that humanity faces the same threats, no matter where we live.",
                "Having a global perspective means realising your health depends on strangers across the world — scientists, supply chains, and solidarity.",
                "COVID forced a global perspective overnight — suddenly, we were all reading the same numbers and hoping for the same vaccine.",
                "A global perspective grew out of necessity: a virus in one country became everyone’s problem within weeks.",
                "The pandemic expanded people’s global perspective — borders felt meaningless when safety required worldwide cooperation.",
                "Developing a global perspective made tolerance feel logical — empathy for others became part of collective survival."
            ],

            # PRO3 — Health and vulnerability awareness
            [
                "The pandemic gave people a deeper awareness of health and vulnerability — you can’t watch global illness without seeing how fragile we all are.",
                "Experiencing collective vulnerability reshaped empathy — when anyone can get sick, compassion stops feeling optional.",
                "Living through a health crisis taught people how unpredictable vulnerability is, and that kindness matters more than toughness.",
                "Health awareness turned personal; once you’ve seen how random illness can be, it’s harder to judge others for struggling.",
                "The pandemic normalised vulnerability — it made people more aware of hidden conditions and gentler toward others’ limits.",
                "Realising how easily health can collapse gave people a new respect for fragility — and for patience with those carrying unseen burdens."
            ],

            # PRO4 — Shift in priorities
            [
                "The pandemic forced a shift in priorities — after so much loss, empathy and patience started to matter more than winning arguments.",
                "A global crisis reordered people’s priorities; survival and solidarity suddenly outranked politics and petty differences.",
                "When lives were on the line, everyone experienced a collective shift in priorities — tolerance replaced trivial fights.",
                "That period reset what people valued: health, family, and decency felt urgent; outrage culture didn’t.",
                "Experiencing crisis triggered a massive shift in priorities — the kind that makes judging others feel pointless.",
                "A shift in priorities is what happens after shared trauma — people stop sweating small differences and start focusing on what keeps us human."
            ],

            # PRO5 — Collective responsibility
            [
                "The pandemic made collective responsibility real — people saw that protecting others starts with everyday choices.",
                "Collective responsibility replaced individualism for a while; tolerance grew from knowing your actions shaped someone else’s safety.",
                "Masking, distancing, and vaccination all taught the same lesson in collective responsibility — that empathy can be a public act.",
                "When health depended on collective responsibility, people learned to think beyond themselves — tolerance followed naturally.",
                "Collective responsibility turned abstract ethics into daily behaviour — looking out for others became normal, not noble.",
                "The experience of collective responsibility reminded people that society only works when we act with patience and tolerance toward one another."
            ],

            # PRO6 — Resilience through compassion
            [
                "The pandemic proved resilience comes through compassion — communities that cared for each other coped best.",
                "Resilience through compassion became a survival skill; patience and tolerance kept households, teams, and cities functioning.",
                "People learned that real resilience isn’t toughness alone — it’s compassion under pressure, holding things together when everything else breaks.",
                "Resilience through compassion showed up in small acts: neighbours checking in, friends delivering food, strangers encouraging each other online.",
                "Communities built resilience through compassion, not competition — tolerance became a strength, not a luxury.",
                "Surviving together taught a truth we’d forgotten: compassion makes people stronger, and shared strength makes people more tolerant."
            ]
        ],
        "con": [
            # CON1 — Stress breeds division
            [
                "Stress breeds division — when people feel unsafe during a pandemic, they stop cooperating and start blaming.",
                "Pandemic stress didn’t unite people; it split them into camps arguing over masks, mandates, and who to trust.",
                "Under pressure, empathy shrinks — stress breeds division faster than it builds understanding.",
                "Crisis magnifies fear and competition; stress made neighbours suspicious, not supportive.",
                "Stress breeds division by pushing people into survival mode — tolerance feels like a luxury when you’re scared.",
                "For all the talk of unity, pandemic stress proved the opposite: tension, tribalism, and short tempers everywhere."
            ],

            # CON2 — Polarisation effect
            [
                "The pandemic amplified the polarisation effect — every debate became a loyalty test instead of a discussion.",
                "Polarisation deepened during the pandemic as people clustered into echo chambers that rewarded outrage over understanding.",
                "The polarisation effect was brutal: masks, mandates, and vaccines became symbols of identity, not health.",
                "Polarisation thrived in crisis — fear and uncertainty pushed people toward their own tribes and away from tolerance.",
                "Public health became politicised, proving that polarisation doesn’t stop for emergencies — it feeds on them.",
                "The pandemic didn’t unite society under a common struggle; the polarisation effect made sure it split even further apart."
            ],

            # CON3 — Fear narrows empathy
            [
                "Fear narrows empathy — when people feel threatened, they stop imagining what others are going through.",
                "The pandemic made fear a daily habit, and fear doesn’t make people kind; it makes them cautious and suspicious.",
                "Fear narrows empathy by shrinking the circle of care — people focus on protecting their own and distrust everyone else.",
                "Under constant threat, tolerance feels unsafe; fear replaces compassion with vigilance.",
                "When fear takes over, empathy feels like weakness — people harden to survive, not to understand.",
                "Fear narrows empathy by rewiring priorities — survival first, understanding later (if ever)."
            ],

            # CON4 — Economic fallout
            [
                "Economic fallout from pandemics doesn’t build tolerance — it deepened frustration and inequality.",
                "Job losses, rising prices, and uncertainty pushed people into survival mode; tolerance doesn’t thrive when rent’s overdue.",
                "Economic fallout replaced empathy with resentment — people blamed governments, bosses, and even neighbours for their struggles.",
                "Inequality widened during the pandemic, and anger followed the same path — hardship divided people instead of uniting them.",
                "Financial stress makes patience expensive; when survival’s on the line, empathy takes a back seat.",
                "Economic fallout fuels zero-sum thinking — tolerance fades when everyone’s fighting over shrinking resources."
            ],

            # CON5 — Moral fatigue
            [
                "Moral fatigue set in after years of crisis — people just ran out of energy to care.",
                "Constant appeals for empathy and sacrifice led to moral fatigue; compassion started feeling like another chore.",
                "Moral fatigue turns kindness into exhaustion — when every headline demands outrage or pity, people go numb.",
                "The pandemic’s endless emergencies drained goodwill; fatigue replaced empathy with apathy.",
                "Moral fatigue breeds cynicism — after too much stress, ‘be kind’ starts sounding naive instead of noble.",
                "By the third year of crisis, moral fatigue had hollowed out tolerance — people protected their peace, not each other."
            ],

            # CON6 — Selective compassion
            [
                "The pandemic exposed selective compassion — empathy stopped at political or ideological lines.",
                "People showed compassion only for those who shared their stance; tolerance became a team uniform.",
                "Selective compassion flourished online — care for your side, contempt for everyone else.",
                "The pandemic taught solidarity, but mostly within tribes; tolerance across divides got thinner, not thicker.",
                "Selective compassion feels like empathy, but it’s really self-confirmation — caring only for the ‘right’ kind of suffering.",
                "When compassion depends on agreement, tolerance isn’t expanding — it’s fragmenting."
            ]
        ]
    },

    "marijuanaCrime": {
        "label": "Marijuana legalisation leads to an increase in violent crime.",
        "pro": [
            # PRO1 — Black-market displacement & cartel adaptation
            [
                "Legalisation doesn’t erase the black market; criminal groups adapt violently to compete with licensed sellers.",
                "Even with legal marijuana, cartels don’t vanish — they only fight harder to protect profits through violence.",
                "When legal shops open, illegal dealers undercut prices, sparking turf wars and violent disputes.",
                "Legalisation shifts criminal power dynamics, often intensifying violence among displaced traffickers.",
                "Regulation pushes black-market dealers to defend territory violently as they lose market share.",
                "Legalisation can destabilise illegal networks, prompting cartels to resort to violence to stay relevant."
            ],

            # PRO2 — Increased availability → more intoxication-related aggression
            [
                "Greater access to cannabis means more people using it, increasing the odds of intoxication-related violence.",
                "Legalisation normalises heavy use, raising the chance of aggression and poor impulse control during conflict.",
                "More use equals more impaired judgement — and more potential for aggression-fuelled altercations.",
                "As consumption rises under legalisation, so does the likelihood of violence tied to intoxicated behaviour.",
                "Legal cannabis makes use more common, and with it comes more cases of aggression from poor inhibition.",
                "Normalised access increases usage, which in turn will amplify violent encounters among intoxicated individuals."
            ],

            # PRO3 — Cannabis shops as robbery targets
            [
                "Weed dispensaries often hold huge amounts of cash — that makes them prime targets for armed robberies.",
                "Legal cannabis shops often operate as cash businesses, which criminals view as easy, high-reward robbery targets.",
                "Cash on the premises turns dispensaries into predictable hotspots for violent break-ins and hold-ups.",
                "When a store is known to be cash-heavy every day, armed thieves take notice — marijuana dispensaries are no exception.",
                "Limited banking access forces dispensaries to store cash, creating the exact conditions that attract violent criminals.",
                "Mix valuable product with large cash reserves and you create a robbery magnet — that’s the reality many legal dispensaries face."
            ],

            # PRO4 — Mental health -> violence”
            [
                "Heavy cannabis use rises after legalisation, and for vulnerable users that means more likelihood of psychosis and paranoia — conditions statistically linked to violent outbursts.",
                "Legal markets boost high-potency products, which can worsen mental-health issues like paranoia and disorganised thinking — the kind of symptoms that can lead to violent incidents.",
                "As legalisation normalises use, more at-risk people self-medicate with cannabis, which can intensify untreated mental illnesses associated with aggressive behaviour.",
                "High-THC strains become widely available after legalisation, increasing episodes of psychotic symptoms — and the increased possibility of real violence connected to them.",
                "Mental-health services often lag behind rising use; when vulnerable users spiral into paranoia or delusion, communities may see more violence as a downstream effect.",
                "Legalisation expands access to potent cannabis, and among susceptible individuals that can trigger mental-health crises where violence becomes more likely."
            ],

            # PRO5 — Cross-border trafficking
            [
                "When dispensaries cluster in neighbourhoods, the sudden surge in foot traffic and loitering can create new hotspots where violence is more likely.",
                "Legalisation changes the ‘routine activity’ of an area — more visitors, more late-night traffic, and more disputes in zones that didn’t have them before.",
                "Neighbourhood disorder can rise when cannabis retail concentrates in particular areas, and violence often follows patterns of environmental stress, not just drugs.",
                "Even legal businesses can disrupt local social dynamics — when stability drops, violent incidents tend to climb in the surrounding blocks.",
                "Zoning laws often push dispensaries into marginal communities, where the added activity can overwhelm informal social controls that keep violence in check.",
                "Legalisation shifts where people gather and when — those routine-traffic changes can unintentionally create micro-areas where violent altercations become more common."
            ],

            # PRO6 — Police diversion of resources
            [
                "Legalisation gives police new regulatory tasks — licensing checks, compliance visits, product audits — leaving fewer officers available to target violent offenders.",
                "When departments redirect staff toward cannabis oversight, the units that normally track violent criminals get thinner, and offenders take advantage of the gap.",
                "Every hour spent managing cannabis regulation is an hour not spent investigating assaults, shootings, or gang activity — the trade-off adds up.",
                "Legal markets create administrative burdens that pull police officers off the street, weakening day-to-day suppression of violent crime.",
                "As enforcement priorities shift toward regulating a new industry, violent offenders face less pressure and more room to operate.",
                "Police capacity is finite; expanding cannabis oversight strains departments and can reduce the intensity of violent-crime policing."
            ]
        ],
        "con": [
            # CON1 — Reduces black-market violence
            [
                "Legalisation actually reduces the illegal trade, cutting violence tied to underground cannabis sales.",
                "Removing prohibition weakens gangs that profit through violent control of illegal cannabis markets.",
                "When cannabis is legalised and regulated, black-market turf wars and violence decline.",
                "Licensed sellers replace street dealers, reducing violent disputes over territory.",
                "Legal cannabis markets undercut the need for violent enforcement by criminal groups.",
                "Eliminating illegal profits curbs the violence once tied to underground distribution of marijuana."
            ],

            # CON2 — Cannabis is not a violent drug
            [
                "Cannabis simply isn’t the kind of drug that fuels violence — it slows people down rather than making them aggressive.",
                "Substances linked to violent crime usually heighten agitation or impulsivity; cannabis does the opposite in most users.",
                "If a drug generally relaxes people, reduces stress, and lowers arousal, it’s hard to claim it drives violent behaviour.",
                "Violent offences tend to involve stimulants or alcohol, not a substance known for making people calmer and more passive.",
                "Cannabis intoxication typically reduces confrontation, not escalates it — the behavioural profile doesn’t match the accusation.",
                "For a substance to increase violence, it needs to raise aggression or impulsive intensity; cannabis rarely triggers either."
            ],

            # CON3 — Police freed to focus on serious crime
            [
                "Legalisation frees police from minor cannabis arrests, letting them focus on violent offenders.",
                "With fewer cannabis prosecutions, officers can redirect efforts toward serious violent crimes.",
                "Ending cannabis prohibition allows police to prioritise high-risk offenders instead of small drug cases.",
                "By removing cannabis from enforcement lists, police can allocate resources to tackling violence.",
                "Legalisation reduces the workload on drug enforcement, improving focus on major crimes.",
                "When cannabis is legal, police time shifts from petty drug cases to serious violent threats."
            ],

            # CON4 — Public health framing reduces risky behaviour
            [
                "Legalisation shifts cannabis into a public-health model - people get education, dosage guidance, and safety messaging — all of which reduce behaviours that escalate into violence.",
                "When governments regulate cannabis, they pair it with campaigns on responsible use, helping prevent the kinds of risky situations that sometimes turn aggressive.",
                "Public-health oversight replaces street-level improvisation; regulated products, safety labels, and warnings all steer people away from choices that heighten violent risk.",
                "Legal markets allow honest conversations about mental health, impairment, and safe use — that transparency reduces the impulsive, unsafe behaviours linked to conflict.",
                "Health-based regulation promotes slower, safer consumption patterns rather than the chaotic, high-risk environments of underground markets where violence is more common.",
                "Treating cannabis as a health issue rather than a criminal one encourages caution, moderation, and informed use — a combination that lowers the odds of violent incidents."
            ],

            # CON5 — Economic stability reduces crime
            [
                "Legal cannabis brings steady jobs, new storefronts, and tax revenue — the kind of economic stability that pushes violent crime down, not up.",
                "When communities have new employment and revenue streams, desperation-driven violence drops; legal cannabis quietly strengthens those local foundations.",
                "Legalisation injects money into neighbourhoods that need it most, easing the social pressures linked to violent offending.",
                "A regulated cannabis economy funds schools, treatment, and community programs — investments proven to reduce violence long-term.",
                "Stable jobs and predictable income from legalisation replace the instability that often fuels violent crime in high-stress areas.",
                "Economic uplift from legal markets improves social conditions overall, making violence less attractive and less necessary."
            ],

            # CON6 — Cannabis use is not strongly linked to aggression
            [
                "Crime shifts are usually driven by  things like economic cycles or policing strategies — blaming weed legalisation misreads the data.",
                "Apparent rises in violent crime often line up with housing instability or policing reforms, not cannabis laws.",
                "Legalisation typically coincides with other major policy changes, making it misleading to attribute crime fluctuations to marijuana.",
                "Violent-crime trends follow long-term social patterns, and researchers caution against pinning complex shifts on a single cannabis law.",
                "When violence increases, it’s almost always linked to broader structural pressures — not adults buying regulated cannabis.",
                "Most crime fluctuations reflect confounding factors, not cannabis itself, which makes the legalisation-causes-violence claim scientifically weak."
            ]
        ]
    },

    "regulateCrypto": {
        "label": "Crypto-currencies should be tightly regulated.",
        "pro": [
            # PRO1 — Preventing fraud & scams
            [
                "Tight regulation of crypto-currencies is necessary to protect investors and prevent fraud and scams in the digital asset market.",
                "Regulating crypto-currencies is essential for preventing fraud and scams, ensuring a safer environment for investors.",
                "Crypto-currencies must be tightly regulated to curb fraudulent activities and protect investors from potential scams.",
                "Tight regulation of crypto-currencies can significantly reduce the risk of fraud and scams in the digital asset market.",
                "Regulation of crypto-currencies plays a crucial role in safeguarding against fraud and scams, promoting investor confidence.",
                "To prevent fraud and scams, it's imperative to implement strict regulations on crypto-currencies in the digital asset market."
            ],

            # PRO2 — Investor protection from market manipulation
            [
                "Tight regulations can safeguard investors from potential market manipulation in the crypto-currency space.",
                "Protecting investors from market manipulation is essential and tight regulations can achieve this in the crypto-currency realm.",
                "In the volatile world of crypto-currencies, protecting investors from market manipulation is crucial through tight regulations.",
                "Investor protection from market manipulation is a priority, and tight regulations are imperative in the crypto-currency domain.",
                "Market manipulation poses risks to investors in the crypto-currency realm, making tight regulations essential for their protection.",
                "To shield investors from potential market manipulation, tight regulations are crucial within the world of crypto-currencies."
            ],

            # PRO3 — Financial stability
            [
                "Tight regulations on crypto-currencies are necessary to safeguard financial stability and prevent potential economic disruptions.",
                "Regulating crypto-currencies tightly is crucial for maintaining financial stability and preventing market volatility.",
                "Ensuring tight regulations on crypto-currencies is essential to uphold financial stability and mitigate risks to the economy.",
                "Tightly regulating crypto-currencies is vital to secure financial stability and protect against destabilizing factors in the market.",
                "The implementation of strict regulations on crypto-currencies is imperative to maintain financial stability and reduce systemic risks.",
                "Regulating crypto-currencies tightly is a necessary step to ensure financial stability and minimize potential threats to the economy."
            ],

            # PRO4 — Combating money laundering & illegal activities
            [
                "Tight regulation of crypto-currencies is necessary to combat money laundering and illegal activities effectively.",
                "Regulating crypto-currencies tightly can help in the fight against money laundering and illegal activities.",
                "Combatting money laundering and illegal activities requires strict regulation of crypto-currencies to track transactions effectively.",
                "To effectively combat money laundering and illegal activities, tight regulation of crypto-currencies is imperative.",
                "The fight against money laundering and illegal activities necessitates strict regulation of crypto-currencies to monitor transactions closely.",
                "Strict regulation of crypto-currencies is essential in combating money laundering and illegal activities."
            ],

            # PRO5 — Promoting consumer confidence
            [
                "Tightly regulating crypto-currencies promotes consumer confidence by minimizing the risk of fraud and ensuring fair trading practices.",
                "Regulating crypto-currencies can promote consumer confidence by providing a framework for investor protection and dispute resolution.",
                "Promoting consumer confidence is crucial, and tight regulation of crypto-currencies can help achieve this by ensuring transparency and accountability.",
                "Consumer trust in crypto-currencies can be strengthened through tight regulation, safeguarding against market manipulation and fraudulent activities.",
                "Tight regulation of crypto-currencies can bolster consumer confidence by implementing measures to prevent money laundering and illicit transactions.",
                "Ensuring a secure and transparent trading environment, tight regulation of crypto-currencies is essential to promoting consumer confidence."
            ],

            # PRO6 — Regulating new financial technology
            [
                "Regulating new financial technology like crypto-currencies is essential to ensure consumer protection and prevent fraudulent activities.",
                "The need to regulate new financial technology, such as crypto-currencies, is crucial for maintaining stability in the financial market.",
                "Regulation of new financial technology, including crypto-currencies, is imperative to mitigate risks and protect investors from potential scams.",
                "With the rapid growth of new financial technology like crypto-currencies, it's vital to establish regulatory frameworks that safeguard against exploitation and misconduct.",
                "Regulating emerging financial technology, such as crypto-currencies, is necessary to address potential vulnerabilities and uphold transparency in transactions.",
                "The increasing prominence of new financial technology demands robust regulations to oversee the complex ecosystem of crypto-currencies."
            ]
        ],
        "con": [
            # CON1 — Stifles innovation & creativity
            [
                "Tightly regulating crypto-currencies would limit the potential for innovation and creativity in the financial sector.",
                "Encouraging a more open approach to crypto-currencies can foster new ideas and technological advancements.",
                "Regulating crypto-currencies too tightly could impede entrepreneurial spirit and hinder the development of new financial solutions.",
                "An environment of less regulation for crypto-currencies can lead to greater experimentation and breakthroughs in financial technology.",
                "Imposing strict regulations on crypto-currencies may discourage entrepreneurs from exploring their full potential for innovation.",
                "Allowing room for innovation in the crypto-currency space can pave the way for groundbreaking developments in finance and technology."
            ],

            # CON2 — Hinders financial inclusion
            [
                "Tight regulation of crypto-currencies can hinder financial inclusion, limiting opportunities for the unbanked. Let's promote greater access to financial services.",
                "By fostering a less regulated environment for crypto-currencies, we can empower the unbanked with greater financial inclusion and access to economic opportunities.",
                "Excessive regulation of crypto-currencies could impede financial inclusion for marginalized communities. Let's work towards creating more inclusive financial systems.",
                "Embracing a more open approach to regulating crypto-currencies can help bridge the gap in financial inclusion, providing opportunities for those currently underserved.",
                "Lack of tight regulation on crypto-currencies can pave the way for increased financial inclusion, offering unbanked populations a pathway to economic empowerment and stability.",
                "Restrictive regulations on crypto-currencies may exclude the unbanked from participating in the global economy. We should strive for greater financial inclusion through balanced oversight."
            ],

            # CON3 —Privacy rights at risk
            [
                "Preserving privacy rights in cryptocurrencies is crucial to safeguard individuals from unwarranted surveillance and data exploitation.",
                "Maintaining privacy rights in cryptocurrencies is important to protect individuals from unnecessary surveillance and data exploitation.",
                "Protecting privacy rights in cryptocurrencies is vital to ensure individuals are shielded from unwarranted surveillance and data exploitation.",
                "Upholding privacy rights in cryptocurrencies is necessary to safeguard individuals from unwarranted surveillance and data exploitation.",
                "Respecting privacy rights in cryptocurrencies is essential to protect individuals from unwarranted surveillance and data exploitation.",
                "Defending privacy rights in cryptocurrencies is crucial to ensure individuals are protected from unwarranted surveillance and data exploitation."
            ],

            # CON4 — Stifles market growth
            [
                "Tightly regulating crypto-currencies could stifle market growth, limiting innovation and potential economic benefits.",
                "By preventing overregulation of crypto-currencies, we can allow the market to naturally evolve and expand, unlocking its full potential.",
                "Overregulating crypto-currencies may impede market growth, hindering the emergence of new technologies and financial opportunities.",
                "Looser regulation of crypto-currencies fosters a dynamic market environment that encourages innovation and long-term growth potential.",
                "Restrictive regulations on crypto-currencies could hinder their ability to drive economic growth and technological advancement.",
                "Avoiding tight regulation of crypto-currencies allows the market to flourish organically, fostering innovation and economic development."
            ],

            # CON5 — Enables global participation
            [
                "The lack of tight regulation in crypto-currencies opens up the opportunity for people all over the world to participate, leading to a more inclusive global economy.",
                "By not being tightly regulated, crypto-currencies enable individuals from diverse backgrounds and regions to take part in the digital economy, promoting global participation and financial inclusion.",
                "Loose regulations on crypto-currencies pave the way for worldwide involvement, creating an environment where people from any corner of the globe can contribute to and benefit from the decentralized financial system.",
                "The absence of stringent regulations in crypto-currencies encourages a borderless approach, allowing a truly global network of participants to engage in economic activities without limitations.",
                "Without strict oversight, crypto-currencies empower individuals globally by providing access to a decentralized financial ecosystem, thereby promoting inclusivity and economic participation on a global scale.",
                "Crypto-currencies thrive on their ability to facilitate universal engagement, offering individuals worldwide the opportunity to be part of a borderless financial network that transcends geographical constraints."
            ],

            # CON6 — Reduces bureaucratic barriers
            [
                "Reducing bureaucratic barriers in the cryptocurrency space can foster more efficient innovation and development.",
                "Less regulation of crypto-currencies can lead to reduced bureaucratic barriers, promoting industry growth and innovation.",
                "By reducing bureaucratic barriers, crypto-currencies can thrive in an environment focused on innovation and efficiency.",
                "Minimizing regulatory obstacles for crypto-currencies encourages a more streamlined approach to innovation and development.",
                "When bureaucratic barriers are reduced, crypto-currencies have greater freedom to innovate and grow.",
                "A lighter regulatory touch on crypto-currencies reduces bureaucratic hurdles, fostering faster innovation and adoption."
            ]
        ]
    },

    "cashlessSociety": {
        "label": "Paper money and coins should be phased out.",
        "pro": [
            # PRO1 — Reduces germ transmission
            [
                "Phasing out paper money and coins reduces the spread of germs, promoting a healthier environment for all.",
                "By going cashless, the spread of germs through paper money and coins can be significantly reduced, benefiting public health.",
                "Transitioning away from paper money and coins helps limit the transmission of germs during transactions, contributing to better hygiene practices.",
                "Eliminating paper money and coins minimizes the risk of germ transmission, fostering a cleaner way to conduct financial exchanges.",
                "The move towards digital payments decreases the potential for germ transfer associated with traditional cash transactions, prioritizing public health.",
                "Shifting away from physical currency lowers the chances of spreading germs during monetary interactions, safeguarding community well-being"
            ],

            # PRO2 — Saves production costs
            [
                "Phasing out paper money and coins saves production costs, allowing resources to be redirected to important areas like healthcare or education.",
                "By eliminating paper money and coins, production costs are saved and can be utilized in critical sectors such as healthcare and education.",
                "Savings in production costs from phasing out paper money and coins can be channeled towards vital needs like healthcare and education.",
                "The elimination of paper money and coins leads to saved production costs that can then be allocated to essential areas such as healthcare and education.",
                "With the phase-out of paper money and coins, savings in production costs can benefit crucial sectors like healthcare and education.",
                "The cost savings from phasing out paper money and coins can make a significant impact by supporting key areas such as healthcare or education."
            ],

            # PRO3 — Eliminates counterfeiting
            [
                "Phasing out paper money and coins would eliminate the risk of counterfeiting, making our currency more secure.",
                "By eliminating paper money and coins, we can effectively tackle the issue of counterfeiting in our economy.",
                "Getting rid of paper money and coins is a step towards reducing counterfeiting and safeguarding the value of our currency.",
                "The phase-out of paper money and coins would enhance security by minimizing the possibility of counterfeiting.",
                "With digital transactions on the rise, phasing out paper money and coins could greatly reduce instances of counterfeiting.",
                "Eliminating paper money and coins also eliminates the risk of counterfeiting, ensuring the integrity of our currency."
            ],

            # PRO4 — Encourages digital transactions
            [
                "Phasing out paper money and coins encourages digital transactions, which are often more efficient and convenient for both consumers and businesses.",
                "The move away from paper money and coins promotes digital transactions, offering greater convenience and efficiency for all parties involved.",
                "By phasing out paper money and coins, we can embrace digital transactions that provide enhanced efficiency and convenience for everyone.",
                "Transitioning away from paper money and coins fosters digital transactions, delivering improved efficiency and convenience to consumers and businesses alike.",
                "Replacing paper money and coins with digital transactions can offer increased efficiency and convenience for both individuals and businesses.",
                "The shift towards phasing out paper money and coins in favor of digital transactions presents a compelling opportunity to enhance efficiency and convenience."
            ],

            # PRO5 — Reduces environmental impact
            [
                "Phasing out paper money and coins can greatly reduce our environmental impact by cutting down on waste and conserving resources.",
                "Reducing the use of paper money and coins helps in minimizing environmental impact through decreased waste and resource conservation.",
                "By phasing out paper money and coins, we can make a positive impact on the environment by reducing waste and conserving valuable resources.",
                "The reduction of paper money and coins usage contributes to lessening our environmental impact by cutting down on waste and preserving resources.",
                "Phasing out paper money and coins is beneficial for the environment as it reduces waste production and conserves valuable resources.",
                "Reducing the use of paper money and coins has a positive impact on the environment, leading to decreased waste generation and resource conservation."
            ],

            # PRO6 — Enhances convenience
            [
                "Phasing out paper money and coins enhances convenience by reducing the need to carry physical currency, making transactions smoother and more efficient.",
                "In a digital age, enhancing convenience through phasing out paper money and coins means less time spent counting change and waiting for cash transactions to be processed.",
                "Enhancing convenience is a key reason for phasing out paper money and coins, as it eliminates the hassle of dealing with loose change and bulky wallets.",
                "By phasing out paper money and coins, we can enhance convenience by streamlining payment processes and reducing the risk of loss or theft associated with physical currency.",
                "The move to phase out paper money and coins is driven by the desire to enhance convenience for consumers in an increasingly fast-paced world dominated by digital transactions.",
                "Enhancing convenience through phasing out paper money and coins reflects the shift towards modernizing financial systems to better serve individuals' evolving needs."
            ]
        ],
        "con": [
            # CON1 — Accessibility
            [
                "Paper money and coins should not be phased out because they are accessible to all, especially for the unbanked population who rely on cash transactions for daily expenses.",
                "The accessibility of paper money and coins is crucial, particularly for those without access to banking services who depend on physical currency for their financial needs.",
                "Phasing out paper money and coins would hinder financial inclusion as these forms of payment are easily accessible to everyone, including those with limited access to digital banking.",
                "It's important to consider the accessibility aspect when discussing phasing out paper money and coins, as many people still heavily rely on physical currency for their day-to-day transactions.",
                "Accessibility is a key factor in the debate around phasing out paper money and coins, especially for marginalized communities who may not have access to digital payment methods.",
                "The accessibility of paper money and coins plays a vital role in ensuring financial inclusivity, particularly for individuals who do not have easy access to digital or online banking services."
            ],

            # CON2 — Backup during emergencies
            [
                "During emergencies, paper money and coins are essential as backup when electronic payment systems fail due to power outages or technical issues.",
                "In times of crisis, having access to paper money and coins can be crucial when electronic payment systems become unreliable due to power outages or technical issues.",
                "The presence of paper money and coins provides a reliable backup option during emergencies when electronic payment systems may be disrupted by power outages or technical issues.",
                "Having physical currency like paper money and coins is important for backup during emergencies, especially when electronic payment systems are affected by power outages or technical issues.",
                "In the event of emergencies, reliance on paper money and coins as backup becomes vital if electronic payment systems experience disruptions due to power outages or technical issues.",
                "Paper money and coins play a critical role as backup in emergencies, ensuring transactions can still occur even when electronic payment systems falter due to power outages or technical issues."
            ],

            # CON3 — Reliability in remote areas
            [
                "The use of paper money and coins ensures reliability even in remote areas with limited access to digital infrastructure.",
                "In remote areas with limited access to digital infrastructure, paper money and coins provide a reliable form of currency.",
                "Paper money and coins offer reliability in areas with limited access to digital infrastructure, where technology may not be readily available.",
                "In regions with limited access to digital infrastructure, paper money and coins ensure a reliable means of transaction.",
                "The reliability of paper money and coins is especially important in remote areas with limited access to digital infrastructure.",
                "Regions with limited access to digital infrastructure rely on paper money and coins for a secure means of transactions."
            ],

            # CON4 — Tangible value and security
            [
                "The tangible value of paper money and coins provides a physical representation of wealth that people can hold and feel secure about.",
                "In an increasingly digital world, the tangible value of paper money and coins offers a sense of security and stability.",
                "Paper money and coins offer tangible value, providing a physical representation of wealth that many find reassuring in uncertain times.",
                "The tangible value of paper money and coins goes beyond mere currency - it represents security in an ever-changing world.",
                "Amidst the rise of digital transactions, the tangible value of paper money and coins remains important for many who seek a physical connection to their wealth.",
                "The tactile experience offered by paper money and coins contributes to their tangible value, offering reassurance in an intangible digital age."
            ],

            # CON5 — Preserves privacy & anonymity
            [
                "The preservation of paper money and coins is essential for maintaining privacy and anonymity in financial transactions, safeguarding individuals' personal information.",
                "In a digital world, the retention of paper money and coins ensures that people can still make purchases with privacy and anonymity, protecting their financial autonomy.",
                "Privacy and anonymity are fundamental rights, and the use of paper money and coins upholds these principles by allowing discreet financial transactions.",
                "Retaining paper money and coins is vital to uphold privacy and anonymity in financial dealings, providing individuals with a secure means of conducting transactions.",
                "The continued existence of paper money and coins is crucial for preserving the privacy and anonymity necessary for personal financial decisions.",
                "Paper money and coins play an indispensable role in enabling private, anonymous transactions, which are essential for individual financial autonomy."
            ],

            # CON6 — Cultural significance
            [
                "Paper money and coins are deeply rooted in our cultural history, symbolizing our collective identity and heritage.",
                "The use of paper money and coins is intertwined with our cultural traditions, reflecting the values and beliefs passed down through generations.",
                "Throughout history, paper money and coins have served as tangible symbols of our shared cultural heritage, connecting us to the past and shaping our present.",
                "Paper money and coins hold immense cultural significance, embodying the traditions and values that define our national identity.",
                "The preservation of paper money and coins is essential for upholding our cultural legacy, serving as physical manifestations of historical continuity and tradition.",
                "Embracing paper money and coins preserves a vital aspect of our cultural heritage, honoring the customs and symbolism ingrained in their use."
            ]
        ]
    },

    "indoPacific": {
        "label": "Tensions in the Indo-Pacific are on the rise.",
        "pro": [
            # PRO1 — Territorial disputes
            [
                "Territorial disputes in the Indo Pacific region have intensified, with conflicting claims over islands and sea areas.",
                "Territorial conflicts in the South China Sea are exacerbating tensions in the Indo-Pacific area.",
                "Tensions are mounting in the Indo-Pacific, largely driven by ongoing territorial disputes in the South China Sea.",
                "Ongoing territorial disputes in the South China Sea are a key factor behind the increasing tensions in the Indo-Pacific.",
                "The unresolved territorial disputes in the South China Sea are adding to the escalating tensions in the Indo-Pacific region.",
                "The South China Sea territorial disputes remain a major source of tension contributing to instability across the broader Indo-Pacific region."
            ],

            # PRO2 — Economic competition
            [
                "The competition for economic dominance among regional players is contributing to the escalating tensions in the Indo-Pacific.",
                "Amidst competing economic interests, the Indo-Pacific region is witnessing a concerning surge in tensions that demands international attention.",
                "Competing economic agendas are driving up tensions in the Indo-Pacific, raising concerns about potential repercussions for regional stability.",
                "Rising geopolitical competition driven by economic interests is amplifying tensions across the Indo-Pacific region.",
                "The pursuit of economic advantage by various players in the Indo-Pacific is fueling an environment of heightened tension and uncertainty.",
                "Economic rivalries in the Indo-Pacific region are exacerbating existing tensions, posing significant challenges to stability."
            ],

            # PRO3 — Strategic competition between US and China
            [
                "The strategic competition between US and China is driving up tensions in the Indo-Pacific region, posing a significant challenge to regional stability.",
                "Heightened strategic competition between US and China is contributing to increased tensions in the Indo-Pacific, raising concerns about potential conflict and instability.",
                "The intensifying rivalry between US and China is fueling tensions in the Indo-Pacific, amplifying security challenges and geopolitical complexities in the region.",
                "Escalating strategic competition between US and China is exacerbating tensions in the Indo-Pacific, necessitating careful diplomatic navigation to prevent escalation.",
                "Increased strategic competition between US and China is adding to the existing tensions in the Indo-Pacific, necessitating a nuanced approach to manage potential conflicts.",
                "Tensions in the Indo-Pacific are escalating due to the intensifying strategic competition between US and China, creating uncertainty and potential risks for all involved."
            ],

            # PRO4 — Historical animosities
            [
                "The historical animosities resurfacing in the region are contributing to the rising tensions in the Indo-Pacific.",
                "The resurgence of historical animosities is a key factor fueling the escalating tensions in the Indo-Pacific.",
                "Rising tensions in the Indo-Pacific can be attributed to the reemergence of historical animosities in the region.",
                "Historical animosities resurfacing have added to the already volatile situation in the Indo-Pacific.",
                "The reappearance of historical animosities is exacerbating geopolitical tensions in the Indo-Pacific region.",
                "Tensions are increasing as deep-rooted historical animosities resurface in the Indo-Pacific."
            ],

            # PRO5 — Increased assertiveness of regional actors
            [
                "The increased assertiveness of regional actors is contributing to the escalating tensions in the Indo-Pacific region.",
                "Rising assertiveness among regional actors is a key factor fueling tensions in the Indo-Pacific.",
                "Amid increasing assertiveness of regional actors, tensions in the Indo-Pacific continue to mount.",
                "The Indo-Pacific is witnessing heightened tensions due to the growing assertiveness of regional actors.",
                "Increased assertiveness of regional actors is exacerbating existing tensions, posing challenges for stability in the Indo-Pacific.",
                "Tensions are mounting in the Indo-Pacific as regional actors display greater assertiveness."
            ],

            # PRO6 — Military build-up by regional powers
            [
                "The military build-up by regional powers in the Indo-Pacific is heightening tensions and sparking fears of conflict.",
                "Rising military presence from regional powers is contributing to heightened tensions in the Indo-Pacific region.",
                "Increased militarization by regional powers is fueling tensions and instability in the Indo-Pacific.",
                "The escalating military build-up by regional powers is exacerbating tensions and raising concerns about potential conflict in the Indo-Pacific.",
                "Growing military capabilities of regional powers are adding to the already tense situation in the Indo-Pacific region.",
                "Military build-up by regional powers is a key factor driving up tensions and security concerns in the Indo-Pacific."
            ]
        ],
        "con": [
            # CON1 — Economic interdependence promotes stability
            [
                "The economic interdependence among countries in the Indo-Pacific fosters mutual interests and promotes stability by providing incentives for peaceful cooperation instead of confrontation.",
                "Stability in the Indo-Pacific is supported by the economic interdependence among countries, which provides incentives for peaceful cooperation, not confrontation.",
                "Incentives for peaceful cooperation in the region are fostered by the economic interdependence among countries in the Indo-Pacific, promoting stability.",
                "The economic interdependence among countries in the Indo-Pacific fosters mutual interests and promotes stability through incentives for peaceful cooperation rather than confrontation.",
                "Economic interdependence in the Indo-Pacific region creates mutual interests and promotes stability by incentivizing peaceful cooperation over confrontation.",
                "The promotion of stability in the Indo-Pacific is bolstered by economic interdependence, which encourages peaceful cooperation over confrontation"
            ],

            # CON2 — Treaty alliances deter conflict
            [
                "Treaty alliances serve as a crucial deterrent to conflict in the Indo-Pacific, signalling strong commitment to security and dissuading aggressive actions.",
                "By signalling unwavering commitment to security, treaty alliances effectively deter aggressive actions that could escalate tensions in the Indo-Pacific.",
                "The existence of treaty alliances in the Indo-Pacific region serves as an effective deterrent against potential conflicts, contributing to regional stability.",
                "Treaty alliances play a pivotal role in deterring conflict by demonstrating a steadfast commitment to mutual security in the Indo-Pacific region.",
                "In the Indo-Pacific, treaty alliances act as a significant deterrent to conflict by discouraging aggressive actions through their strong commitment to security.",
                "The presence of treaty alliances in the Indo-Pacific region acts as a powerful deterrent to potential conflicts, promoting stability and peace."
            ],

            # CON3 — Conflict resolution mechanisms
            [
                "The presence of conflict resolution mechanisms helps maintain stability in the Indo-Pacific region by addressing disputes through peaceful means.",
                "Effective conflict resolution mechanisms contribute to promoting long-term stability in the Indo-Pacific by addressing disputes peacefully and preventing tension escalation.",
                "In the Indo-Pacific, having conflict resolution mechanisms in place reduces the likelihood of tensions rising by facilitating peaceful dispute resolutions.",
                "In the Indo-Pacific, the existence of conflict resolution mechanisms contributes to preventing the escalation of tensions through peaceful dispute resolution.",
                "Conflict resolution mechanisms play a crucial role in reducing the risk of escalating tensions in the Indo-Pacific by addressing disputes through peaceful means.",
                "The availability of conflict resolution mechanisms is essential for maintaining stability in the Indo-Pacific region by peacefully addressing disputes and preventing tension escalation."
            ],

            # CON4 — Regional security cooperation
            [
                "The increasing regional security cooperation in the Indo-Pacific enhances trust and collective capability to manage potential sources of tension, contributing to overall stability.",
                "Growing regional security cooperation among Indo-Pacific nations is a positive indication for reducing tensions and promoting stability in the region.",
                "Increased regional security cooperation in the Indo-Pacific fosters a sense of mutual trust and strengthens the ability to address potential sources of tension, fostering stability.",
                "Efforts to enhance regional security cooperation in the Indo-Pacific show commitment towards managing potential sources of tension and promoting overall stability.",
                "With rising regional security cooperation, countries in the Indo-Pacific are better equipped to address potential sources of tension, thus contributing to overall stability.",
                "The strengthening regional security cooperation among Indo-Pacific nations reflects a proactive approach towards managing potential sources of tension and maintaining stability."
            ],

            # CON5 — Multilateral forums ease tensions
            [
                "Participation in multilateral forums allows for open and constructive dialogue, helping to ease tensions in the Indo-Pacific region.",
                "By engaging in multilateral forums, countries can work towards peaceful resolutions and de-escalation of conflicts in the Indo-Pacific.",
                "Multilateral forums enable meaningful discussions that promote mutual respect and cooperation, contributing to stability in the Indo-Pacific region.",
                "The exchange of ideas within multilateral forums promotes understanding and consensus-building, mitigating potential conflicts in the Indo-Pacific.",
                "Through multilateral forums, nations have a platform to address concerns and find common ground, reducing tensions in the Indo-Pacific.",
                "Participating in multilateral forums fosters an environment conducive to diplomacy, ultimately promoting peace and stability in the Indo-Pacific."
            ],

            # CON6 — Diplomatic efforts prevent escalation 
            [
                "Ongoing diplomatic efforts are essential for maintaining stability in the Indo-Pacific region and preventing the rise of tensions.",
                "Diplomatic engagement plays a crucial role in de-escalating potential conflicts and fostering peaceful resolutions in the Indo-Pacific.",
                "Efforts towards diplomatic dialogue and negotiations are vital for mitigating tensions and promoting cooperation in the Indo-Pacific region.",
                "Continuous diplomatic initiatives contribute to stability in the Indo-Pacific, reducing the likelihood of escalating tensions.",
                "The pursuit of diplomatic solutions is paramount in preventing heightened tensions and promoting peaceful coexistence in the Indo-Pacific.",
                "Sustained diplomatic engagement is key to averting rising tensions and fostering collaboration among nations in the Indo-Pacific."
            ]
        ]
    },

    "reduceAid": {
        "label": "The government should reduce spending on foreign aid.",
        "pro": [
            # PRO1 — Prioritising domestic needs
            [
                "We need to reduce government spending on foreign aid in order to strengthen our economy and improve the quality of life for citizens.",
                "It's important for the government to focus on domestic needs by reducing spending on foreign aid, prioritising the well-being of our own citizens.",
                "By reallocating funds from foreign aid to domestic needs, the government can ensure that our own citizens receive the support they need.",
                "Prioritising domestic needs over foreign aid is essential for the government to ensure the well-being of our own citizens.",
                "The government should reduce spending on foreign aid in order to prioritise domestic needs and support our own citizens first.",
                "To better meet domestic needs, it's crucial for the government to decrease spending on foreign aid and redirect resources accordingly."
            ],

            # PRO2 — Reducing national debt
            [
                "Reducing national debt is crucial, and cutting back on foreign aid would help in achieving this goal.",
                "Cutting spending on foreign aid is necessary to reduce our national debt and improve our financial future.",
                "By reducing spending on foreign aid, the government can make significant strides in lowering the national debt.",
                "To effectively reduce our national debt, the government must prioritise cutting back on foreign aid expenditure.",
                "Reducing spending on foreign aid is a practical step towards addressing the pressing issue of national debt.",
                "The government's focus should be on reducing national debt, which means making tough decisions like cutting back on foreign aid."
            ],

            # PRO3 — Focusing on internal development
            [
                "Redirecting funds from foreign aid to internal development will help address domestic needs more effectively.",
                "By focusing on internal development, the government can prioritise improving infrastructure and public services.",
                "The emphasis on internal development allows for targeted investment in critical sectors to drive economic growth.",
                "Shifting the focus to internal development enables the government to directly address pressing social and economic challenges.",
                "Prioritising internal development efforts ensures that resources are allocated to benefit local communities and citizens.",
                "Directing attention towards internal development empowers the government to strengthen domestic institutions and support sustainable progress."
            ],

            # PRO4 — Addressing local poverty
            [
                "Reducing spending on foreign aid would enable us to prioritise addressing local poverty and investing in our own communities.",
                "Addressing local poverty should be our main focus, rather than allocating resources to foreign aid programs.",
                "We have a responsibility to address local poverty before prioritising foreign aid spending.",
                "By reducing spending on foreign aid, we can better address the pressing issue of local poverty in our own country.",
                "Focusing on addressing local poverty is crucial for the well-being of our communities, making it a priority over foreign aid funding.",
                "Our primary concern should be addressing local poverty, which requires reallocating resources from foreign aid."
            ],

            # PRO5 — Improving public services
            [
                "Reducing spending on foreign aid will allow the government to allocate more resources towards improving public services for our citizens here at home.",
                "By cutting spending on foreign aid, the government can prioritise and enhance public services for our citizens, addressing critical needs at home.",
                "Redirecting funds from foreign aid to improve public services domestically is a sound strategy for better serving the needs of our citizens.",
                "The redirection of funds from foreign aid to domestic public services can lead to tangible improvements in the lives of our citizens.",
                "Shifting focus from foreign aid to bolstering domestic public services is crucial for ensuring the well-being of our own citizens.",
                "Emphasising investment in domestic public services over foreign aid can significantly elevate the standard of living for our citizens."
            ],

            # PRO6 — Investing in national infrastructure
            [
                "Investing in national infrastructure should take precedence over foreign aid spending.",
                "Prioritising national infrastructure is crucial, especially when considering the allocation of funds for foreign aid.",
                "Focusing on national infrastructure is a higher priority compared to allocating resources to foreign aid programs.",
                "National infrastructure development deserves more attention and funding than foreign aid initiatives.",
                "When it comes to budget allocation, supporting national infrastructure should come before foreign aid spending.",
                "The emphasis on national infrastructure should outweigh the focus on foreign aid in government expenditure."
            ]
        ],
        "con": [
            # CON1 — Promotes global stability
            [
                "Foreign aid promotes global stability by helping to prevent conflicts and disrupt cycles of poverty and instability.",
                "By investing in foreign aid, we contribute to global stability by addressing the root causes of conflicts and instability.",
                "Supporting foreign aid is crucial for promoting global stability and preventing the spread of conflicts and instability.",
                "Reducing spending on foreign aid would undermine efforts to promote global stability and address root causes of conflicts.",
                "Global stability is closely linked to foreign aid, as it plays a key role in preventing conflicts and addressing poverty at its core.",
                "Investing in foreign aid is essential for promoting global stability by addressing systemic issues that can lead to conflicts and instability."
            ],

            # CON2 — Fosters goodwill and diplomacy
            [
                "Fostering goodwill and diplomacy through foreign aid initiatives helps build strong relationships with other countries, leading to peaceful resolutions to international disputes.",
                "When we invest in foreign aid, we are investing in fostering goodwill and diplomacy, which is crucial for maintaining positive relationships with other nations.",
                "Foreign aid plays a vital role in fostering goodwill and diplomacy, ultimately contributing to the promotion of peace and stability on a global scale.",
                "The provision of foreign aid is an essential tool for fostering goodwill and diplomacy, strengthening ties with other nations and promoting peaceful resolutions to conflicts.",
                "Fostering goodwill and diplomacy through foreign aid initiatives is key to developing strong international partnerships that can lead to constructive diplomatic relations.",
                "By maintaining or increasing spending on foreign aid, governments can continue to foster goodwill and promote diplomacy, contributing positively towards international relations."
            ],

            # CON3 — Addresses humanitarian crises
            [
                "Foreign aid is essential in addressing humanitarian crises, providing life-saving assistance to vulnerable populations affected by natural disasters and conflict.",
                "By not reducing spending on foreign aid, we can continue to address humanitarian crises and provide support to those affected by natural disasters and conflict.",
                "Cutting spending on foreign aid would hinder our ability to address humanitarian crises and provide life-saving assistance to vulnerable populations in need.",
                "Reducing spending on foreign aid would mean turning our backs on addressing humanitarian crises and providing vital support to vulnerable populations.",
                "Maintaining current levels of spending on foreign aid is crucial for addressing humanitarian crises and providing essential assistance to those in need.",
                "We cannot afford to reduce spending on foreign aid, as it plays a critical role in addressing humanitarian crises and supporting vulnerable populations."
            ],

            # CON4 — Supports economic development
            [
                "Investing in economic development through foreign aid can lead to job creation and poverty reduction in developing countries.",
                "Foreign aid aimed at economic development helps build sustainable livelihoods and improve living standards in impoverished nations.",
                "Supporting economic development through foreign aid is crucial for creating employment opportunities and fostering long-term prosperity in struggling economies.",
                "By prioritising economic development through foreign aid, we can empower individuals, reduce poverty, and stimulate growth in emerging markets.",
                "Promoting economic development through foreign aid is an effective way to uplift communities, spur entrepreneurship, and enhance global stability.",
                "Focusing on economic development through foreign aid supports the creation of sustainable livelihoods and contributes to overall prosperity in developing nations."
            ],

            # CON5 — Counters extremism and terrorism
            [
                "Foreign aid is crucial in countering extremism and terrorism by addressing root causes such as poverty and lack of education.",
                "Reducing foreign aid would undermine efforts to counter extremism and terrorism by neglecting the factors that contribute to radicalization.",
                "By investing in foreign aid, we can address social inequality and reduce the susceptibility of communities to extremist ideologies and terrorist recruitment.",
                "Supporting foreign aid is essential for addressing the root causes of radicalization, including poverty and lack of educational opportunities.",
                "Cutting spending on foreign aid would weaken efforts to combat extremism and terrorism by ignoring the underlying factors that drive radicalization.",
                "Foreign aid plays a critical role in countering extremism and terrorism by tackling the conditions that foster radicalization, such as poverty and lack of access to education."
            ],

            # CON6 — International partnerships 
            [
                "Maintaining foreign aid funding is crucial for strengthening our international partnerships and promoting global stability.",
                "Investing in foreign aid is essential for building strong international partnerships and fostering cooperation among nations.",
                "Supporting foreign aid programs is vital for enhancing our international partnerships and working together with other countries to address global issues.",
                "Sustaining foreign aid allocation plays a key role in strengthening international partnerships and advancing mutual interests with other nations.",
                "Preserving foreign aid resources is important for nurturing international partnerships and collaborating with other countries on shared goals.",
                "Ensuring continued support for foreign aid is necessary to strengthen our international partnerships and promote diplomatic relations with other nations."
            ]
        ]
    },

    "insularUSA": {
        "label": "The U.S. should not intervene in foreign disputes.",
        "pro": [
            # PRO1 — Respecting sovereignty
            [
                "Respecting sovereignty is crucial in international relations, and the U.S. should prioritize respecting other nations' autonomy instead of intervening.",
                "Intervening in foreign disputes undermines the principle of sovereignty, which is essential for maintaining peaceful relations between nations.",
                "By respecting sovereignty, the U.S. can set a positive example for other countries and promote a more cooperative approach to global issues.",
                "Sovereignty should be upheld as a fundamental principle in international affairs to ensure mutual respect and non-interference among nations.",
                "The U.S. can better foster trust and cooperation with other countries by upholding their sovereignty and refraining from unnecessary interventions.",
                "Respect for sovereignty fosters stability in international relations, creating an environment conducive to diplomatic resolutions rather than unilateral actions."
            ],

            # PRO2 — Avoiding escalation
            [
                "Intervening in foreign disputes can lead to escalation, making the situation more dangerous. The U.S. should prioritize avoiding potential conflicts for global stability.",
                "Avoiding intervention in foreign disputes helps prevent escalation and reduces the risk of getting involved in potential conflicts. Global stability is paramount for the U.S.",
                "The U.S. must steer clear of intervening in foreign disputes to avoid escalation and potential conflicts, safeguarding global stability.",
                "By refraining from intervening in foreign disputes, the U.S. can prevent escalation and minimize the risk of being drawn into potential conflicts, promoting global stability.",
                "To maintain global stability, it's crucial for the U.S. to refrain from intervening in foreign disputes and thus avoid any potential escalation or conflicts.",
                "Avoiding intervention in foreign disputes is essential for preventing escalation and steering clear of potential conflicts, aligning with the goal of promoting global stability."
            ],

            # PRO3 — Focusing on internal development
            [
                "Focusing on domestic issues allows the U.S. to address internal challenges effectively, rather than intervening in foreign disputes.",
                "By prioritizing domestic issues, the U.S. can better address its own challenges instead of getting involved in foreign conflicts.",
                "The U.S. should prioritize domestic issues over foreign disputes to effectively tackle internal challenges.",
                "Prioritizing domestic issues enables the U.S. to address internal challenges more effectively without intervening in foreign disputes.",
                "By focusing on domestic issues, the U.S. can effectively address internal challenges without being entangled in foreign disputes.",
                "To effectively handle internal challenges, it's crucial for the U.S. to focus on domestic issues rather than intervening in foreign disputes."
            ],

            # PRO4 — Respecting self-determination
            [
                "Respecting self-determination entails refraining from meddling in other nations' internal affairs, promoting stable international relations.",
                "Honoring self-determination involves abstaining from involvement in foreign conflicts, fostering peaceful global interactions.",
                "Upholding self-determination means avoiding interference in the sovereign decisions of other countries, encouraging mutual respect among nations.",
                "Adhering to self-determination necessitates refraining from intervening in the internal matters of other states, advocating for diplomatic non-interference principles.",
                "Embracing self-determination implies abstaining from meddling in the domestic issues of other nations, fostering a climate of respectful diplomacy.",
                "Championing self-determination involves respecting the autonomy of other nations and refraining from intervention, promoting harmonious international relationships."
            ],

            # PRO5 — Reducing military spending
            [
                "Reducing military spending by staying out of foreign conflicts allows resources to be redirected towards domestic needs within the U.S.",
                "Staying out of foreign disputes can lead to reduced military spending, freeing up resources for domestic needs in the U.S.",
                "By avoiding intervention in foreign disputes, the U.S. can cut down on military spending and focus on domestic priorities.",
                "Not getting involved in foreign conflicts means less money spent on the military and more available for addressing domestic issues in the U.S.",
                "Avoiding entanglement in foreign disputes enables a shift of resources from military spending to addressing domestic needs within the U.S.",
                "Withdrawing from foreign conflicts can result in decreased military spending, allowing for greater investment in domestic priorities."
            ],

            # PRO6 — Promoting diplomatic solutions
            [
                "Promoting diplomatic solutions can lead to long-lasting peace and stability, avoiding the need for military intervention.",
                "Emphasizing dialogue and peaceful resolutions can prevent further escalation of conflicts, making intervention unnecessary.",
                "Focusing on diplomatic solutions allows for collaboration with other nations, creating a united front without resorting to intervention.",
                "Prioritizing diplomatic solutions demonstrates a commitment to international cooperation and conflict resolution without resorting to military action.",
                "Supporting diplomatic efforts reinforces the principles of negotiation and compromise as effective tools in resolving disputes without intervening militarily.",
                "Advocating for diplomatic solutions showcases a dedication to finding peaceful resolutions that benefit all parties involved, negating the need for intervention."
            ]
        ],
        "con": [
            # CON1 — Promotes democracy 
            [
                "Intervening in foreign disputes can promote democracy and foster a more stable global community.",
                "Promoting democracy through intervention in foreign conflicts can contribute to a more peaceful world.",
                "Supporting democratic movements in other countries is a key way to promote stability and peace globally.",
                "By intervening in foreign disputes, the U.S. can help establish democratic values and principles around the world.",
                "Promoting democracy through foreign intervention aligns with the goal of creating a more stable and peaceful international environment.",
                "Intervention in foreign disputes for the purpose of promoting democracy can lead to greater global stability and cooperation."
            ],

            # CON2 — Protects human rights
            [
                "Intervening in foreign disputes to protect human rights is crucial for upholding global justice and morality.",
                "The U.S. has a duty to intervene in foreign disputes to protect human rights and prevent humanitarian crises.",
                "Protecting human rights through intervention is essential to uphold the values of freedom and dignity for all people.",
                "When innocent lives are at stake, intervention to protect human rights becomes an urgent imperative for the international community.",
                "The moral obligation to protect human rights necessitates intervention in foreign disputes where atrocities are being committed.",
                "Intervening in foreign disputes to safeguard human rights aligns with fundamental principles of justice and compassion."
            ],

            # CON3 — Ensures global stability
            [
                "Intervening in foreign disputes is essential to ensure global stability, which is crucial for economic growth and prosperity.",
                "Global stability is a key factor for economic growth and prosperity. Intervening in foreign disputes can help achieve this important goal.",
                "To maintain global stability, it's imperative to intervene in foreign disputes. This plays a significant role in promoting economic growth and prosperity.",
                "Ensuring global stability is vital for economic growth and prosperity. Intervening in foreign disputes can be instrumental in achieving this objective.",
                "Intervention in foreign disputes is necessary to secure global stability, which directly impacts economic growth and prosperity.",
                "Global stability is a cornerstone of economic growth and prosperity. Intervening in foreign disputes contributes significantly to maintaining this stability."
            ],

            # CON4 — Prevents humanitarian crises
            [
                "Intervening in foreign disputes is crucial to prevent humanitarian crises and save lives.",
                "The U.S. has a moral obligation to intervene in foreign disputes and prevent humanitarian crises.",
                "Preventing humanitarian crises should drive the U.S. to intervene in foreign disputes and protect vulnerable populations.",
                "Intervening in foreign disputes can alleviate suffering and prevent humanitarian crises on a global scale.",
                "To prevent humanitarian crises, the U.S. must be willing to intervene in foreign disputes when necessary.",
                "Protecting human lives is paramount, which is why intervening in foreign disputes to prevent humanitarian crises is essential."
            ],

            # CON5 — Counters extremism 
            [
                "Intervening in foreign disputes is crucial to counter terrorism and prevent extremist groups from gaining power.",
                "To effectively counter terrorism, the U.S. must be willing to intervene in foreign disputes when necessary.",
                "The U.S. has a responsibility to intervene in foreign disputes as part of its efforts to counter terrorism and protect national security.",
                "Intervention in foreign disputes is essential for countering terrorism and preventing the spread of extremist ideologies.",
                "Countering terrorism often requires intervention in foreign disputes to disrupt the activities of extremist groups and maintain global stability.",
                "In order to effectively counter terrorism, proactive measures such as intervention in foreign disputes are necessary to address security threats at their source."
            ],

            # CON6 — International law
            [
                "Upholding international law through intervention promotes stability and security in the global community.",
                "By upholding international law, the U.S. can prevent human rights abuses and promote justice in foreign conflicts.",
                "Intervening to uphold international law demonstrates a commitment to fairness and equality on the world stage.",
                "Upholding international law through intervention helps establish norms that discourage aggression and protect vulnerable populations.",
                "By supporting interventions to uphold international law, the U.S. showcases its dedication to a more just and peaceful world.",
                "Intervening in foreign disputes to uphold international law is crucial for fostering cooperation among nations and preventing further conflict."
            ]
        ]
    },

    "chinaSanctions": {
        "label": "China will increase its trade sanctions against Australia.",
        "pro": [
            # PRO1 — Protecting economic security
            [
                "China is taking action to protect its economic security in response to Australia's ban on Huawei.",
                "The escalating trade sanctions from China are a direct result of Australia's threat to China's interests by banning Huawei.",
                "Australia's ban on Huawei has put China's interests at risk, leading to increased trade sanctions against Australia.",
                "In response to Australia's ban on Huawei, China is imposing stronger trade sanctions to safeguard its own economic interests.",
                "The growing trade sanctions from China are a clear reaction to the threat posed by Australia's ban on Huawei.",
                "Australia's actions against Huawei have prompted China to take measures to protect its economic security through increased trade sanctions."
            ],

            # PRO2 — Retaliation for COVID-19 inquiry
            [
                "Australia's support for an inquiry into the origins of COVID-19 has caused displeasure in China, leading to potential trade sanctions.",
                "China is not happy with Australia's push for an investigation into the origins of COVID-19, which could result in increased trade sanctions against Australia.",
                "Due to Australia's backing for an inquiry into the origins of COVID-19, China might escalate trade sanctions as a form of protest.",
                "The disagreement over COVID-19 origin investigations has strained China-Australia relations, potentially resulting in heightened trade sanctions from China.",
                "Australia's call for an inquiry into the origins of COVID-19 has sparked tension with China and could trigger further trade sanctions.",
                "Tensions between China and Australia have risen due to disagreements over the origin inquiry, possibly leading to escalated trade sanctions by China."
            ],

            # PRO3 — Criticism of human rights record
            [
                "China is likely to escalate trade sanctions against Australia due to the latter's criticism of China's human rights record.",
                "With Australia openly criticizing China's human rights record, it's probable that China will further tighten its trade sanctions against Australia.",
                "The recent tensions between China and Australia over human rights issues may lead to an increase in trade sanctions imposed by China.",
                "Australia's vocal stance on China's human rights has irked Chinese officials, potentially resulting in heightened trade sanctions from China.",
                "As a consequence of Australia condemning China's human rights record, there could be an uptick in trade sanctions imposed by China.",
                "The strained relations between China and Australia regarding human rights may prompt China to intensify its trade sanctions against Australia."
            ],

            # PRO4 — Asserting dominance in the region
            [
                "China's potential increase in trade sanctions against Australia could be a move to assert dominance in the Asia-Pacific region.",
                "The possibility of China escalating trade sanctions against Australia may be aimed at asserting its dominance in the Asia-Pacific region.",
                "Increasing trade sanctions against Australia could be China's way of flexing its muscles and asserting dominance in the Asia-Pacific region.",
                "China's consideration of further trade sanctions against Australia may reflect its ambition to strengthen dominance in the Asia-Pacific region.",
                "The prospect of heightened trade sanctions on Australia by China might serve as a means to consolidate dominance within the Asia-Pacific region.",
                "If China enforces additional trade sanctions on Australia, it could be part of efforts to establish supremacy in the Asia-Pacific region."
            ],

            # PRO5 — Reducing military spending
            [
                "China sees Australia's alliance with the US as a threat to its interests, leading to potential increase in trade sanctions.",
                "Australia's close ties with the US could prompt China to escalate trade sanctions as a means of exerting pressure.",
                "The perception of Australia aligning closely with the US is prompting China to consider further trade sanctions.",
                "In response to Australia's alignment with the US, China may intensify trade sanctions against Australia.",
                "China regards Australia's partnership with the US as a challenge, potentially resulting in heightened trade restrictions.",
                "The growing alignment between Australia and the US is causing China to contemplate imposing additional trade sanctions."
            ],

            # PRO6 —Sending a message to other countries
            [
                "By increasing trade sanctions against Australia, China is sending a strong message to deter other countries from challenging its economic influence.",
                "Increasing trade sanctions against Australia serves as a warning to others, showing China's determination to maintain its economic influence.",
                "China's move to increase trade sanctions against Australia aims to discourage other countries from challenging its economic influence.",
                "The decision to escalate trade sanctions against Australia is part of China's strategy to dissuade other countries from challenging its economic influence.",
                "By imposing additional trade sanctions on Australia, China is demonstrating its resolve to prevent challenges to its economic influence.",
                "Increasing trade sanctions against Australia is a clear signal from China that it will not tolerate challenges to its economic influence."
            ]
        ],
        "con": [
            # CON1 — Economic dependence 
            [
                "China is unlikely to escalate trade sanctions against Australia because it heavily relies on Australian resources for its industries and economy.",
                "Due to its heavy dependence on Australian resources, China will likely refrain from increasing trade sanctions against Australia.",
                "The significant reliance of China's industries and economy on Australian resources makes it improbable for them to intensify trade sanctions against Australia.",
                "Considering its heavy dependence on Australian resources, China is not expected to heighten trade sanctions against Australia.",
                "China's reliance on Australian resources serves as a compelling reason for them to avoid escalating trade sanctions against Australia.",
                "The deep-rooted dependence of Chinese industries and economy on Australian resources diminishes the likelihood of imposing further trade sanctions against Australia."
            ],

            # CON2 — Mutual economic interests
            [
                "The strong economic ties between China and Australia make it unlikely for China to escalate trade sanctions, as it would also harm its own economic interests.",
                "China's deep economic interdependence with Australia suggests that further trade sanctions are unlikely, given the mutual impact on both countries' economies.",
                "Given the significant economic interdependence between China and Australia, it is improbable that China will intensify trade sanctions against Australia.",
                "The close economic relationship between China and Australia indicates that increasing trade sanctions would have adverse effects on both countries' economies.",
                "Considering the extensive economic interdependence, it is improbable for China to impose additional trade sanctions on Australia.",
                "The mutual economic interests shared by China and Australia make it unlikely for China to escalate trade sanctions, as it would negatively affect both economies."
            ],

            # CON3 — Global trade reputation
            [
                "China values its global trade reputation, making it unlikely to escalate trade sanctions against Australia and risk damaging its standing in the international market.",
                "Given China's global trade reputation, it is improbable for them to heighten trade sanctions against Australia as it could result in international backlash and harm their position in the global market.",
                "Considering China's global trade reputation, intensifying trade sanctions against Australia may lead to international backlash and tarnish its standing in the global market.",
                "With a focus on its global trade reputation, China is unlikely to increase trade sanctions against Australia and risk detrimental effects on its international market standing.",
                "China's emphasis on its global trade reputation makes it improbable for them to escalate trade sanctions against Australia given the potential damage to their standing in the international market.",
                "The importance of its global trade reputation makes it unlikely for China to increase trade sanctions against Australia and jeopardize its position in the international market."
            ],

            # CON4 — Maintaining stability
            [
                "To maintain stability in their relationship, China is likely to refrain from escalating trade sanctions against Australia.",
                "Given the current political tensions, it would be in China's best interest to avoid further escalation of trade sanctions against Australia.",
                "China understands the need to avoid exacerbating political tensions and may opt not to increase trade sanctions on Australia.",
                "In light of the existing political strains, it is probable that China will seek to prevent further escalation by refraining from imposing additional trade sanctions on Australia.",
                "In order to de-escalate political tensions, China may decide against implementing further trade sanctions on Australia.",
                "Considering the delicate state of their relationship, it is foreseeable that China will prioritize avoiding further political tensions by refraining from increasing trade sanctions against Australia."
            ],

            # CON5 — Impact on Chinese businesses
            [
                "Increasing trade sanctions against Australia could lead to significant losses for Chinese businesses operating there, which may serve as a deterrent for China.",
                "Chinese businesses in Australia would suffer significant losses if trade sanctions were increased, making it an unlikely move by China.",
                "The potential impact on Chinese companies operating in Australia is a strong reason for China to avoid increasing trade sanctions against the country.",
                "China would be wary of increasing trade sanctions against Australia due to the potential negative impact on Chinese businesses operating there.",
                "The significant losses that Chinese companies may incur from increasing trade sanctions against Australia could deter China from taking such actions.",
                "The potential economic repercussions on Chinese businesses in Australia are likely to discourage China from escalating trade sanctions against the country."
            ],

            # CON6 — Desire for regional stability
            [
                "China wants stability in the region, so they are unlikely to escalate trade sanctions against Australia.",
                "With a desire for regional stability, China is expected to pursue diplomatic solutions rather than increase trade sanctions on Australia.",
                "Given China's goal of maintaining regional stability, it is unlikely that they will intensify trade sanctions against Australia.",
                "China's focus on regional stability suggests that they will opt for diplomatic measures instead of escalating trade sanctions against Australia.",
                "Their desire for stability in the region makes it improbable for China to heighten trade sanctions against Australia.",
                "Considering their aim for regional stability, China is likely to seek diplomatic resolutions rather than imposing additional trade sanctions on Australia."
            ]
        ]
    },

    "aussieSubs": {
        "label": "Australia should not acquire nuclear submarines.",
        "pro": [
            # PRO1 — Environmental impact
            [
                "The environmental impact of nuclear waste from acquiring nuclear submarines is a serious concern that cannot be overlooked.",
                "Considering the long-term risks to marine ecosystems and public health, the disposal of nuclear waste from nuclear submarines is a major issue.",
                "The potential environmental consequences of handling and disposing nuclear waste from nuclear submarines raise significant concerns.",
                "Acquiring nuclear submarines raises valid worries about the environmental impact of managing and storing nuclear waste.",
                "The management and disposal of nuclear waste from nuclear submarines require careful consideration due to their potential long-term effects on the environment.",
                "Concerns about the environmental impact of handling and disposing nuclear waste should be a key factor in the decision regarding acquiring nuclear submarines."
            ],

            # PRO2 — High costs
            [
                "Acquiring nuclear submarines would be an unnecessary cost for Australia with limited strategic value and inappropriate technology compared to traditional submarines.",
                "The exorbitant cost of maintaining nuclear technology for submarines is a valid reason why Australia should not acquire nuclear submarines.",
                "The expense of maintaining nuclear technology for submarines would strain Australia's defense budget, impacting other critical areas like healthcare and education.",
                "Australia should consider the financial burden of maintaining nuclear technology for submarines, which could divert resources from essential sectors like healthcare and education.",
                "The high cost of maintaining nuclear technology for submarines raises concerns about its impact on Australia's defense budget and allocation of resources to other vital areas.",
                "Considering the cost implications, acquiring nuclear submarines may strain Australia's defense budget and hinder investment in crucial sectors such as healthcare and education."
            ],

            # PRO3 — Risk of nuclear accidents
            [
                "The risk of nuclear accidents at sea is a valid concern when considering the acquisition of nuclear submarines.",
                "Nuclear submarines bring about the genuine risk of nuclear accidents at sea, jeopardizing maritime safety and the environment.",
                "One major drawback of acquiring nuclear submarines is the potential for nuclear accidents at sea, which could have devastating consequences for marine life and ecosystems.",
                "The possibility of nuclear accidents at sea raises serious doubts about the prudence of Australia acquiring nuclear submarines.",
                "Acquiring nuclear submarines comes with the inherent risk of nuclear accidents at sea, posing significant threats to maritime safety and environmental health.",
                "The risk of nuclear accidents at sea underscores the need for careful consideration before Australia decides to acquire nuclear submarines."
            ],

            # PRO4 — Regional stability
            [
                "Acquiring nuclear submarines could escalate tensions and jeopardize regional stability in the Asia-Pacific.",
                "The acquisition of nuclear submarines may heighten security concerns and destabilize the delicate balance in the region.",
                "Opting for nuclear submarines could potentially disrupt the security dynamics and provoke neighboring countries in the region.",
                "Acquiring nuclear submarines might undermine regional stability and amplify security challenges in the Asia-Pacific area.",
                "Investing in nuclear submarines could have far-reaching implications on regional stability and security dynamics.",
                "The decision to acquire nuclear submarines could have significant ramifications for regional stability and security in the Asia-Pacific."
            ],

            # PRO5 — Arms race escalation
            [
                "Acquiring nuclear submarines could lead to an escalation in arms race, raising tensions and destabilizing global security.",
                "The potential for an arms race escalation is a valid concern with Australia acquiring nuclear submarines, as it can heighten global security risks.",
                "There is a real risk of an arms race escalation if Australia acquires nuclear submarines, impacting the stability of global security dynamics.",
                "Australia acquiring nuclear submarines raises the potential for an arms race escalation, which could have serious implications for global security.",
                "The potential for an arms race escalation is a significant reason to reconsider Australia's acquisition of nuclear submarines and its impact on global security.",
                "With the acquisition of nuclear submarines, there is a genuine risk of escalating an arms race, posing threats to the stability of global security dynamics."
            ],

            # PRO6 — Public opposition to nuclear proliferation
            [
                "The majority of Australians are against nuclear proliferation, making the acquisition of nuclear submarines a controversial choice.",
                "Public sentiment in Australia is firmly against nuclear proliferation, which undermines the case for acquiring nuclear submarines.",
                "Acquiring nuclear submarines contradicts the widespread public opposition to nuclear proliferation in Australia.",
                "Australia's strong public stance against nuclear proliferation raises concerns about the decision to acquire nuclear submarines.",
                "Given the public's clear opposition to nuclear proliferation, acquiring nuclear submarines would face significant backlash in Australia.",
                "In light of widespread public opposition to nuclear proliferation, the move to acquire nuclear submarines lacks popular support."
            ]
        ],
        "con": [
            # CON1 — Enhances strategic deterrence
            [
                "Australia's acquisition of nuclear submarines will strengthen its strategic deterrence capabilities, deterring potential threats and bolstering regional stability.",
                "Enhanced strategic deterrence through nuclear submarines will enable Australia to effectively safeguard its maritime interests and contribute to regional security.",
                "By acquiring nuclear submarines, Australia can enhance its strategic deterrence posture, signaling its commitment to protecting national security and regional stability.",
                "The acquisition of nuclear submarines empowers Australia with enhanced strategic deterrence, reinforcing its ability to defend against emerging security challenges in the region.",
                "Nuclear submarines offer Australia an advanced means of strategic deterrence, elevating its capacity to protect vital maritime interests and ensure regional stability.",
                "With nuclear submarines, Australia can significantly boost its strategic deterrence capabilities, underscoring its dedication to upholding peace and security in the region."
            ],

            # CON2 — Extended operational range
            [
                "Nuclear submarines offer an extended operational range, enabling Australia to project power and influence across a wider area.",
                "With their extended operational range, nuclear submarines can conduct missions further from home, enhancing Australia's strategic capabilities.",
                "The extended operational range of nuclear submarines will enable Australia to effectively patrol distant waters and protect its interests.",
                "Australia acquiring nuclear submarines means having the ability to operate across a broader area due to their extended operational range.",
                "Extended operational range is a key advantage of nuclear submarines for Australia, allowing for enhanced strategic reach and presence.",
                "The extended operational range of nuclear submarines provides Australia with the capability to expand its maritime influence and security efforts."
            ],

            # CON3 — Advanced technology transfer
            [
                "Australia should consider acquiring nuclear submarines to benefit from advanced technology transfer, which can enhance its naval capabilities and defense posture.",
                "The acquisition of nuclear submarines by Australia would facilitate advanced technology transfer, improving its naval capabilities and defense posture.",
                "By acquiring nuclear submarines, Australia can leverage advanced technology transfer to strengthen its naval capabilities and defense posture.",
                "Acquiring nuclear submarines would enable Australia to tap into advanced technology transfer, bolstering its naval capabilities and defense posture.",
                "With the potential for advanced technology transfer, acquiring nuclear submarines could significantly elevate Australia's naval capabilities and defense posture.",
                "The acquisition of nuclear submarines offers Australia the opportunity for advanced technology transfer, leading to a marked improvement in its naval capabilities and defense posture."
            ],

            # CON4 — Increases defense capabilities
            [
                "Acquiring nuclear submarines will bolster Australia's defense capabilities, enhancing its ability to protect its waters and interests.",
                "Increased defense capabilities through nuclear submarines will enable Australia to effectively defend its maritime territories and resources.",
                "By acquiring nuclear submarines, Australia can strengthen its defense capabilities, deterring potential aggressors and safeguarding its national security.",
                "The acquisition of nuclear submarines would significantly enhance Australia's defense capabilities, ensuring a more robust protection of its maritime interests.",
                "Enhanced defense capabilities from nuclear submarines can fortify Australia's ability to assert sovereignty over strategic maritime areas and vital sea lanes.",
                "Australia stands to benefit from increased defense capabilities with the acquisition of nuclear submarines, providing a stronger deterrent against potential threats in the region."
            ],

            # CON5 — Strengthens military alliances
            [
                "Australia's acquisition of nuclear submarines will strengthen military alliances by offering advanced maritime capabilities to support partner nations' security needs.",
                "By acquiring nuclear submarines, Australia can enhance military alliances through the contribution of advanced maritime assets that align with partner nations' security requirements.",
                "The acquisition of nuclear submarines by Australia will bolster military alliances by providing advanced maritime capabilities that meet the security needs of partner nations.",
                "With nuclear submarines, Australia can build stronger military alliances by contributing advanced maritime assets that are aligned with the security interests of partner nations.",
                "Australia's move to acquire nuclear submarines will fortify military alliances by offering advanced maritime capabilities that cater to the security priorities of partner nations.",
                "Acquiring nuclear submarines will enable Australia to strengthen military alliances through the provision of advanced maritime assets tailored to the security concerns of partner nations."
            ],

            # CON6 — Enhances maritime security
            [
                "The acquisition of nuclear submarines by Australia will significantly enhance maritime security, safeguarding against potential threats and ensuring a safer ocean environment.",
                "By acquiring nuclear submarines, Australia can strengthen its maritime security and better protect its territorial waters from any potential security risks or intrusions.",
                "Nuclear submarines offer Australia an unparalleled advantage in maritime security, allowing for enhanced protection of its vital sea lanes and strategic interests.",
                "Enhanced maritime security through the acquisition of nuclear submarines will enable Australia to effectively counter evolving threats and maintain control over its waters.",
                "Australia's acquisition of nuclear submarines will bolster maritime security, providing the nation with advanced capabilities to deter and respond to potential threats at sea.",
                "With improved maritime security as a priority, the acquisition of nuclear submarines equips Australia to effectively defend its interests and assert greater control over oceanic territories."
            ]
        ]
    }
}


# -------------------------------------------------
# 2. (Helper) picking most different items
# -------------------------------------------------

def pick_most_different(dist_matrix, k=8):
    """
    'Greedy' selection of k items that are mutually far apart
    according to a distance matrix.
    """
    n = dist_matrix.shape[0]
    selected = []

    # Starting with item that is, on average, farthest from all others
    first = np.argmax(dist_matrix.mean(axis=1))
    selected.append(first)

    while len(selected) < k:
        remaining = [i for i in range(n) if i not in selected]
        scores = [dist_matrix[i, selected].min() for i in remaining]
        next_index = remaining[int(np.argmax(scores))]
        selected.append(next_index)

    return selected


def theme_internal_similarities(sim_matrix, n_themes=6, n_variants=6):
    """
    Computing mean within-theme similarity for themes of equal size.
    Assumes rows are ordered by claim, then by variant.
    """
    means = []
    for theme_idx in range(n_themes):
        start = theme_idx * n_variants
        end = start + n_variants
        block = sim_matrix[start:end, start:end]

        # take upper triangle without diagonal
        iu = np.triu_indices(n_variants, k=1)
        vals = block[iu]
        means.append((theme_idx + 1, float(vals.mean())))
    # sort by similarity descending
    means.sort(key=lambda x: x[1], reverse=True)
    return means


# -------------------------------------------------
# 3. Main analysis for a single claim
# -------------------------------------------------

def analyse_claim(claim_key, claim_data, top_k=8):
    claim_label = claim_data["label"]
    pro_groups = claim_data["pro"]
    con_groups = claim_data["con"]

    # Flatten within PRO and CON
    pro_flat = [s for group in pro_groups for s in group]
    con_flat = [s for group in con_groups for s in group]
    all_texts = pro_flat + con_flat

    # TF–IDF vectorisation
    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(all_texts)

    # Similarity & distance (ALL)
    sim_all = cosine_similarity(X)
    dist_all = 1 - sim_all

    # Similarity & distance (PRO-only)
    n_pro = len(pro_flat)
    X_pro = X[:n_pro]
    sim_pro = cosine_similarity(X_pro)
    dist_pro = 1 - sim_pro

    # Similarity & distance (CON-only)
    n_con = len(con_flat)
    X_con = X[n_pro:]
    sim_con = cosine_similarity(X_con)
    dist_con = 1 - sim_con

    # Averages
    def avg_off_diag(sim):
        n = sim.shape[0]
        iu = np.triu_indices(n, k=1)
        return float(sim[iu].mean())

    avg_sim_all = avg_off_diag(sim_all)
    avg_sim_pro = avg_off_diag(sim_pro)
    avg_sim_con = avg_off_diag(sim_con)

    # Top K most different / similar (ALL)
    most_diff_idx = pick_most_different(dist_all, k=top_k)
    # For most similar, sort by average similarity to others
    avg_sim_per_item = sim_all.mean(axis=1)
    most_sim_idx = np.argsort(-avg_sim_per_item)[:top_k]  # descending

    print("\n" + "=" * 80)
    print(f"CLAIM: {claim_label}")
    print("=" * 80 + "\n")

    print("=== AVERAGE SIMILARITY & DISTANCE (ALL ARGUMENTS) ===")
    print(f"Average cosine similarity: {avg_sim_all:.4f}")
    print(f"Average cosine distance:   {1 - avg_sim_all:.4f}\n")

    print("=== AVERAGE SIMILARITY & DISTANCE (PRO ONLY) ===")
    print(f"Average cosine similarity: {avg_sim_pro:.4f}")
    print(f"Average cosine distance:   {1 - avg_sim_pro:.4f}\n")

    print("=== AVERAGE SIMILARITY & DISTANCE (CON ONLY) ===")
    print(f"Average cosine similarity: {avg_sim_con:.4f}")
    print(f"Average cosine distance:   {1 - avg_sim_con:.4f}\n")

    # Top K MOST DIFFERENT (ALL)
    print(f"=== Top {top_k} MOST DIFFERENT arguments (ALL) ===\n")
    for idx in most_diff_idx:
        side = "PRO" if idx < n_pro else "CON"
        local_idx = idx if side == "PRO" else idx - n_pro
        print(f"[{side} {local_idx}] {all_texts[idx]}\n")

    # Top K MOST SIMILAR (ALL)
    print(f"=== Top {top_k} MOST SIMILAR arguments (ALL) ===\n")
    for idx in most_sim_idx:
        side = "PRO" if idx < n_pro else "CON"
        local_idx = idx if side == "PRO" else idx - n_pro
        print(f"[{side} {local_idx}] {all_texts[idx]}\n")

    # PRO-only most different / most similar
    print(f"=== Top {top_k} MOST DIFFERENT PRO arguments ===\n")
    most_diff_pro = pick_most_different(dist_pro, k=min(top_k, n_pro))
    for idx in most_diff_pro:
        print(f"[PRO {idx}] {pro_flat[idx]}\n")

    print(f"=== Top {top_k} MOST SIMILAR PRO arguments ===\n")
    avg_sim_pro_item = sim_pro.mean(axis=1)
    most_sim_pro = np.argsort(-avg_sim_pro_item)[:min(top_k, n_pro)]
    for idx in most_sim_pro:
        print(f"[PRO {idx}] {pro_flat[idx]}\n")

    # CON-only most different / most similar
    n_con = len(con_flat)
    print(f"=== Top {top_k} MOST DIFFERENT CON arguments ===\n")
    most_diff_con = pick_most_different(dist_con, k=min(top_k, n_con))
    for idx in most_diff_con:
        print(f"[CON {idx}] {con_flat[idx]}\n")

    print(f"=== Top {top_k} MOST SIMILAR CON arguments ===\n")
    avg_sim_con_item = sim_con.mean(axis=1)
    most_sim_con = np.argsort(-avg_sim_con_item)[:min(top_k, n_con)]
    for idx in most_sim_con:
        print(f"[CON {idx}] {con_flat[idx]}\n")

    # Within-claim similarities
    pro_theme_means = theme_internal_similarities(sim_pro, n_themes=6, n_variants=6)
    con_theme_means = theme_internal_similarities(sim_con, n_themes=6, n_variants=6)

    print("=== PRO THEMES: internal similarity (most to least) ===")
    for theme_idx, mean_sim in pro_theme_means:
        print(f"PRO theme {theme_idx} — mean within-theme similarity: {mean_sim:.4f}")
    print()

    print("=== CON THEMES: internal similarity (most to least) ===")
    for theme_idx, mean_sim in con_theme_means:
        print(f"CON theme {theme_idx} — mean within-theme similarity: {mean_sim:.4f}")
    print()


# -------------------------------------------------
# 4. Run for ALL claims
# -------------------------------------------------

if __name__ == "__main__":
    for key, data in CLAIMS.items():
        analyse_claim(key, data, top_k=8)
