import spacy
from spacy.training.example import Example
import random


nlp = spacy.blank("en")


ner = nlp.add_pipe("ner")


ner.add_label("PERSON")
ner.add_label("ORG")
ner.add_label("GPE")


TRAIN_DATA = [

("Rahul Sharma lives in Mumbai", {"entities": [(0,13,"PERSON"),(23,30,"GPE")]}),
("Amit Patil works at TCS", {"entities": [(0,10,"PERSON"),(21,24,"ORG")]}),
("Priya Nair joined Infosys", {"entities": [(0,10,"PERSON"),(18,25,"ORG")]}),
("Suresh Reddy is from Hyderabad", {"entities": [(0,12,"PERSON"),(21,30,"GPE")]}),
("Anjali Mehta moved to Pune", {"entities": [(0,12,"PERSON"),(22,26,"GPE")]}),

("Rohit Verma works at Wipro in Bangalore", {"entities": [(0,11,"PERSON"),(21,26,"ORG"),(30,39,"GPE")]}),
("Neha Kulkarni lives in Nagpur", {"entities": [(0,13,"PERSON"),(23,29,"GPE")]}),
("Vikas Gupta joined HDFC Bank", {"entities": [(0,11,"PERSON"),(19,28,"ORG")]}),
("Karan Malhotra works in Delhi", {"entities": [(0,14,"PERSON"),(24,29,"GPE")]}),
("Meera Iyer is employed at Accenture", {"entities": [(0,10,"PERSON"),(26,35,"ORG")]}),

("Arjun Kapoor shifted to Chennai", {"entities": [(0,12,"PERSON"),(24,31,"GPE")]}),
("Pooja Singh works at Reliance Industries", {"entities": [(0,11,"PERSON"),(22,43,"ORG")]}),
("Deepak Yadav lives in Jaipur", {"entities": [(0,12,"PERSON"),(22,28,"GPE")]}),
("Sneha Joshi joined Tech Mahindra", {"entities": [(0,11,"PERSON"),(19,33,"ORG")]}),
("Manish Pandey works in Kolkata", {"entities": [(0,13,"PERSON"),(23,30,"GPE")]}),

("Ankit Jain works at Flipkart", {"entities": [(0,10,"PERSON"),(21,29,"ORG")]}),
("Ritu Agarwal moved to Ahmedabad", {"entities": [(0,12,"PERSON"),(23,32,"GPE")]}),
("Nikhil Sharma works in Gurugram", {"entities": [(0,13,"PERSON"),(23,32,"GPE")]}),
("Swati Mishra joined Paytm", {"entities": [(0,12,"PERSON"),(20,25,"ORG")]}),
("Harsh Vardhan lives in Patna", {"entities": [(0,13,"PERSON"),(23,28,"GPE")]}),

("Aditya Roy works at Amazon India", {"entities": [(0,10,"PERSON"),(21,34,"ORG")]}),
("Kavita Menon lives in Kochi", {"entities": [(0,12,"PERSON"),(22,27,"GPE")]}),
("Ramesh Kumar works in Surat", {"entities": [(0,12,"PERSON"),(22,27,"GPE")]}),
("Shalini Gupta joined ICICI Bank", {"entities": [(0,14,"PERSON"),(22,33,"ORG")]}),
("Tarun Bansal works in Noida", {"entities": [(0,12,"PERSON"),(22,27,"GPE")]}),

("Divya Shah moved to Vadodara", {"entities": [(0,10,"PERSON"),(21,29,"GPE")]}),
("Ajay Devgan works at Zee Studios", {"entities": [(0,11,"PERSON"),(22,33,"ORG")]}),
("Sonam Kapoor lives in Chandigarh", {"entities": [(0,12,"PERSON"),(22,33,"GPE")]}),
("Rajesh Khanna worked in Mumbai", {"entities": [(0,13,"PERSON"),(23,30,"GPE")]}),
("Vijay Sethupathi works at Sun Pictures", {"entities": [(0,16,"PERSON"),(27,39,"ORG")]}),

("Kriti Sanon moved to Delhi", {"entities": [(0,11,"PERSON"),(21,26,"GPE")]}),
("Ranveer Singh works at YRF Studios", {"entities": [(0,13,"PERSON"),(24,35,"ORG")]}),
("Alia Bhatt lives in Mumbai", {"entities": [(0,10,"PERSON"),(20,27,"GPE")]}),
("Varun Dhawan joined Dharma Productions", {"entities": [(0,12,"PERSON"),(20,40,"ORG")]}),
("Tiger Shroff works in Mumbai", {"entities": [(0,12,"PERSON"),(22,29,"GPE")]}),

("Mukesh Ambani leads Reliance Industries", {"entities": [(0,13,"PERSON"),(20,41,"ORG")]}),
("Ratan Tata founded Tata Group", {"entities": [(0,10,"PERSON"),(19,29,"ORG")]}),
("Nandan Nilekani works at Infosys", {"entities": [(0,16,"PERSON"),(27,34,"ORG")]}),
("Kiran Mazumdar leads Biocon", {"entities": [(0,15,"PERSON"),(22,28,"ORG")]}),
("Sundar Pichai works at Google", {"entities": [(0,14,"PERSON"),(25,31,"ORG")]}),

("Ayesha Khan lives in Lucknow", {"entities": [(0,11,"PERSON"),(21,28,"GPE")]}),
("Farhan Akhtar works at Excel Entertainment", {"entities": [(0,14,"PERSON"),(25,45,"ORG")]}),
("Imran Khan lives in Bhopal", {"entities": [(0,10,"PERSON"),(20,26,"GPE")]}),
("Zoya Akhtar works at Tiger Baby Films", {"entities": [(0,11,"PERSON"),(22,41,"ORG")]}),
("Saif Ali Khan lives in Mumbai", {"entities": [(0,12,"PERSON"),(22,29,"GPE")]}),

("Anushka Sharma works at Clean Slate Films", {"entities": [(0,14,"PERSON"),(25,43,"ORG")]}),
("Virat Kohli lives in Delhi", {"entities": [(0,11,"PERSON"),(21,26,"GPE")]}),


("MS Dhoni works at Chennai Super Kings", {"entities": [(0,8,"PERSON"),(18,39,"ORG")]}),
("Hardik Pandya lives in Baroda", {"entities": [(0,13,"PERSON"),(23,29,"GPE")]}),

("Rohit Sharma works at Mumbai Indians", {"entities": [(0,12,"PERSON"),(22,37,"ORG")]}),
]

optimizer = nlp.initialize()

for i in range(30):
    random.shuffle(TRAIN_DATA)
    losses = {}

    for text, annotations in TRAIN_DATA:
        doc = nlp.make_doc(text)
        example = Example.from_dict(doc, annotations)
        nlp.update([example], losses=losses)

    print(f"Iteration {i}, Losses: {losses}")

nlp.to_disk("custom_ner_model")
print("✅ Model trained and saved successfully!")