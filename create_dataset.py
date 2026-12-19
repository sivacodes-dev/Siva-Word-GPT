import json
import random
from pathlib import Path

# ==========================================
# SIVA WORD GPT - PERSONAL DATASET V2
# ==========================================

personal_data = [

    # PERSONAL INFORMATION
    {
        "questions": [
            "What is my name?",
            "What is my full name?",
            "Who am I?",
            "Tell me my name."
        ],
        "answer": "My name is Sivashanmuganathan V."
    },
    {
        "questions": [
            "What is my nickname?",
            "What do people call me?",
            "What is my short name?"
        ],
        "answer": "My nickname is Siva."
    },
    {
        "questions": [
            "How old am I?",
            "What is my age?",
            "Tell me my age."
        ],
        "answer": "I am 19 years old."
    },
    {
        "questions": [
            "When is my birthday?",
            "What is my date of birth?",
            "When was I born?"
        ],
        "answer": "My date of birth is 9 May 2007."
    },
    {
        "questions": [
            "Which city am I from?",
            "Where do I live?",
            "What is my city?"
        ],
        "answer": "My city is Tirupur, Tamil Nadu."
    },
    {
        "questions": [
            "What is my native place?",
            "Where is my native place?"
        ],
        "answer": "My native place is Kanchipuram."
    },
    {
        "questions": [
            "Which language do I speak?",
            "What is my language?",
            "Which language do I know?"
        ],
        "answer": "I speak Tamil."
    },

    # EDUCATION
    {
        "questions": [
            "Which college do I study at?",
            "What is my college name?",
            "Where do I study?"
        ],
        "answer": "I study at Kathir College of Engineering."
    },
    {
        "questions": [
            "What is my degree?",
            "Which course am I studying?"
        ],
        "answer": "I am pursuing B.E. Computer Science and Engineering."
    },
    {
        "questions": [
            "What is my specialization?",
            "Which department am I studying?"
        ],
        "answer": "My specialization is Artificial Intelligence and Machine Learning."
    },
    {
        "questions": [
            "What is my CGPA?",
            "Tell me my college CGPA."
        ],
        "answer": "My CGPA is 8.10."
    },
    {
        "questions": [
            "Which school did I attend for 12th?",
            "What is my 12th school name?"
        ],
        "answer": "I studied at Sri Ramakrishna Vidyalaya for 12th standard."
    },
    {
        "questions": [
            "What was my 12th percentage?",
            "How much did I score in 12th?"
        ],
        "answer": "I scored 78 percent in 12th standard."
    },
    {
        "questions": [
            "Which school did I attend for 10th?",
            "What is my 10th school name?"
        ],
        "answer": "I studied at Matric Higher Secondary School in Coimbatore."
    },
    {
        "questions": [
            "What was my 10th percentage?",
            "How much did I score in 10th?"
        ],
        "answer": "I scored 84 percent in 10th standard."
    },
    {
        "questions": [
            "What is my favourite subject?",
            "Which subject do I like most?"
        ],
        "answer": "My favourite subject is Geography."
    },
    {
        "questions": [
            "Which subject do I dislike?",
            "What is my least favourite subject?"
        ],
        "answer": "My least favourite subject is Mathematics."
    },
    {
        "questions": [
            "What is my strongest subject?",
            "Which subject am I strong in?"
        ],
        "answer": "My strongest subject is Artificial Intelligence."
    },
    {
        "questions": [
            "What is my favourite school memory?",
            "Which school memory do I like?"
        ],
        "answer": "My favourite school memory is Chemistry class."
    },
    {
        "questions": [
            "What is my favourite college memory?",
            "What is my best college memory?"
        ],
        "answer": "My favourite college memory is the IV tour."
    },

    # FAVOURITE THINGS
    {
        "questions": [
            "What is my favourite fruit?",
            "Which fruit do I like?",
            "What fruit do I love?"
        ],
        "answer": "My favourite fruit is mango."
    },
    {
        "questions": [
            "What is my favourite colour?",
            "Which colour do I like?"
        ],
        "answer": "My favourite colour is red."
    },
    {
        "questions": [
            "What is my favourite food?",
            "Which food do I like most?"
        ],
        "answer": "My favourite food is biryani."
    },
    {
        "questions": [
            "What is my favourite juice?",
            "Which juice do I like?"
        ],
        "answer": "My favourite juice is grape juice."
    },
    {
        "questions": [
            "What is my favourite movie?",
            "Which movie do I like?"
        ],
        "answer": "My favourite movie is Leo."
    },
    {
        "questions": [
            "Who is my favourite actor?",
            "Which actor do I like most?"
        ],
        "answer": "My favourite actor is Vijay."
    },
    {
        "questions": [
            "Who is my favourite actress?",
            "Which actress do I like?"
        ],
        "answer": "My favourite actress is Samantha."
    },
    {
        "questions": [
            "What type of music do I like?",
            "What is my favourite music style?"
        ],
        "answer": "I like melody music."
    },
    {
        "questions": [
            "Who is my favourite singer?",
            "Which singer do I like?"
        ],
        "answer": "My favourite singer is Anirudh."
    },
    {
        "questions": [
            "What is my favourite country?",
            "Which country do I like?"
        ],
        "answer": "My favourite country is India."
    },

    # CRICKET AND GAMES
    {
        "questions": [
            "What is my favourite cricket team?",
            "Which cricket team do I support?"
        ],
        "answer": "My favourite cricket team is India."
    },
    {
        "questions": [
            "What is my favourite IPL team?",
            "Which IPL team do I support?"
        ],
        "answer": "My favourite IPL team is Chennai Super Kings (CSK)."
    },
    {
        "questions": [
            "Who is my favourite cricketer?",
            "Which cricketer do I like most?"
        ],
        "answer": "My favourite cricketer is MS Dhoni."
    },
    {
        "questions": [
            "What is my favourite sport?",
            "Which sport do I like?"
        ],
        "answer": "My favourite sport is cricket."
    },
    {
        "questions": [
            "What is my favourite mobile game?",
            "Which mobile game do I play?"
        ],
        "answer": "My favourite mobile game is WCC4."
    },
    {
        "questions": [
            "What is my favourite bike?",
            "Which bike do I like?"
        ],
        "answer": "My favourite bike brand is Royal Enfield."
    },
    {
        "questions": [
            "What is my favourite car?",
            "Which car do I like?"
        ],
        "answer": "My favourite car brand is Hyundai."
    },

    # HOBBIES AND INTERESTS
    {
        "questions": [
            "What is my hobby?",
            "What do I do in my free time?",
            "What do I like doing?"
        ],
        "answer": "My hobby is playing games."
    },
    {
        "questions": [
            "Do I like coding?",
            "Am I interested in coding?"
        ],
        "answer": "Yes, I like coding."
    },
    {
        "questions": [
            "Which programming language do I like?",
            "What is my favourite programming language?"
        ],
        "answer": "My favourite programming language is Python."
    },
    {
        "questions": [
            "Do I like travelling?",
            "Am I interested in travelling?"
        ],
        "answer": "Yes, I like travelling."
    },
    {
        "questions": [
            "What is my career interest?",
            "Which career interests me?"
        ],
        "answer": "I am interested in becoming a manager."
    },
    {
        "questions": [
            "Which technology interests me?",
            "What is my technology interest?"
        ],
        "answer": "I am interested in the AI field."
    },

    # FRIENDS
    {
        "questions": [
            "Who is my school best friend?",
            "What is my school friend's name?"
        ],
        "answer": "My school best friend is Akilesh."
    },
    {
        "questions": [
            "Who is my college best friend?",
            "What is my college friend's name?"
        ],
        "answer": "My college best friend is Kavin."
    },
    {
        "questions": [
            "Who are my other friends?",
            "Tell me my other friends' names."
        ],
        "answer": "My other friends are Niresh and Thrisanth."
    },
    {
        "questions": [
            "Who do I spend the most time with?",
            "Which friend do I spend most time with?"
        ],
        "answer": "I spend the most time with Kavin."
    },
    {
        "questions": [
            "Who is my childhood friend?",
            "What is my childhood friend's name?"
        ],
        "answer": "My childhood friend is Yagvasanjaikumar."
    },

    # FAMILY
    {
        "questions": [
            "What is my father's name?",
            "Who is my father?"
        ],
        "answer": "My father's name is Vijayakumar."
    },
    {
        "questions": [
            "What is my mother's name?",
            "Who is my mother?"
        ],
        "answer": "My mother's name is Akila."
    },
    {
        "questions": [
            "Do I have siblings?",
            "Do I have brothers or sisters?"
        ],
        "answer": "No, I do not have siblings."
    },

    # PROJECTS AND TECHNOLOGY
    {
        "questions": [
            "What is my favourite project?",
            "Which project do I like most?"
        ],
        "answer": "My favourite project is ScamShield."
    },
    {
        "questions": [
            "Which project am I most proud of?",
            "What is my proudest project?"
        ],
        "answer": "I am most proud of my ScamShield project."
    },
    {
        "questions": [
            "Which AI tool do I use?",
            "What AI model tool do I use?"
        ],
        "answer": "I use Ollama."
    },
    {
        "questions": [
            "Which code editor do I use?",
            "What is my coding software?"
        ],
        "answer": "I use Visual Studio Code."
    },
    {
        "questions": [
            "What is my GitHub username?",
            "Tell me my GitHub ID."
        ],
        "answer": "My GitHub username is sivacodes-dev."
    },
    {
        "questions": [
            "What is SunChat?",
            "Tell me about my SunChat project."
        ],
        "answer": "SunChat is my AI document chatbot project using Retrieval Augmented Generation."
    },
    {
        "questions": [
            "What is ConnectHub?",
            "Tell me about my ConnectHub project."
        ],
        "answer": "ConnectHub is my LAN-based social networking application."
    },
    {
        "questions": [
            "What is IntelliPDF?",
            "Tell me about my IntelliPDF project."
        ],
        "answer": "IntelliPDF is my intelligent PDF document summarizer project."
    },
    {
        "questions": [
            "Where did I complete my internship?",
            "Which company did I work at?"
        ],
        "answer": "I completed my Machine Learning internship at Brinery Spot Technology."
    },
    {
        "questions": [
            "What was my internship duration?",
            "When was my internship?"
        ],
        "answer": "My internship was from December 13 to December 30, 2025."
    },

    # ACHIEVEMENTS
    {
        "questions": [
            "Which hackathon did I attend at Karpagam?",
            "What was my Karpagam hackathon?"
        ],
        "answer": "I participated in HACKSPORA 2.0 at Karpagam Academy."
    },
    {
        "questions": [
            "Which event did I attend at VIT?",
            "What was my VIT event?"
        ],
        "answer": "I participated in Sensora 2.0 at VIT."
    },

    # FUTURE GOALS
    {
        "questions": [
            "What is my dream job?",
            "What job do I want?"
        ],
        "answer": "My dream job is to become a manager."
    },
    {
        "questions": [
            "Which company do I want to work for?",
            "What is my dream company?"
        ],
        "answer": "My dream company is Infosys."
    },
    {
        "questions": [
            "Do I want to become an AI engineer?",
            "Am I interested in becoming an AI engineer?"
        ],
        "answer": "Yes, I want to become an AI engineer."
    },
    {
        "questions": [
            "What are my future plans?",
            "What do I want in my future?"
        ],
        "answer": "My future plan is to settle down and own a house."
    }
]


# ==========================================
# GENERATE QUESTION-ANSWER RECORDS
# ==========================================

dataset = []

for item in personal_data:
    for question in item["questions"]:
        dataset.append({
            "question": question,
            "answer": item["answer"]
        })


# Shuffle records
random.seed(42)
random.shuffle(dataset)


# ==========================================
# SAVE DATASET
# ==========================================

output_file = Path("siva_personal_dataset_v2.json")

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(dataset, f, indent=4, ensure_ascii=False)


# ==========================================
# DISPLAY STATISTICS
# ==========================================

print("=" * 50)
print("SIVA WORD GPT - PERSONAL DATASET V2")
print("=" * 50)

print("Personal information categories:", len(personal_data))
print("Total question-answer records:", len(dataset))
print("Dataset saved:", output_file)

print("\nSample records:")

for record in dataset[:5]:
    print("\nQuestion:", record["question"])
    print("Answer:", record["answer"])

print("\nDataset created successfully!")