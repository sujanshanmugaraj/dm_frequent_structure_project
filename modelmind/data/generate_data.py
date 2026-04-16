"""Generate synthetic domain model data for ModelMind"""
import json, random, os

random.seed(42)

DOMAINS = ["hospital", "banking", "ecommerce", "university", "library",
           "restaurant", "airline", "insurance", "crm", "inventory"]

def make_model(domain, model_id, quality="good"):
    classes, associations, generalizations = [], [], []
    cid = 0

    def cls(name, stereotype="Class"):
        nonlocal cid
        cid += 1
        classes.append({"id": f"c{cid}", "name": name, "stereotype": stereotype})
        return f"c{cid}"

    def assoc(src, tgt, name):
        associations.append({"id": f"a{len(associations)+1}", "name": name,
                              "source": src, "target": tgt,
                              "sourceCardinality": "1", "targetCardinality": "*"})

    def gen(parent, child):
        generalizations.append({"id": f"g{len(generalizations)+1}",
                                  "general": parent, "specific": child})

    if domain == "hospital":
        p = cls("Person"); pat = cls("Patient"); doc = cls("Doctor")
        nur = cls("Nurse"); dep = cls("Department"); app = cls("Appointment")
        med = cls("Medicine"); treat = cls("Treatment")
        gen(p, pat); gen(p, doc); gen(p, nur)
        assoc(doc, dep, "worksIn"); assoc(pat, app, "schedules")
        assoc(doc, app, "attends"); assoc(treat, med, "uses")
        if quality == "good":
            ward = cls("Ward"); bed = cls("Bed")
            assoc(dep, ward, "contains"); assoc(ward, bed, "has")

    elif domain == "banking":
        acc = cls("Account"); sav = cls("SavingsAccount"); chk = cls("CheckingAccount")
        cust = cls("Customer"); txn = cls("Transaction"); branch = cls("Branch")
        loan = cls("Loan"); card = cls("Card")
        gen(acc, sav); gen(acc, chk)
        assoc(cust, acc, "owns"); assoc(acc, txn, "records")
        assoc(branch, acc, "manages"); assoc(cust, loan, "applies")
        if quality == "good":
            emp = cls("Employee"); assoc(branch, emp, "employs")

    elif domain == "ecommerce":
        prod = cls("Product"); cat = cls("Category"); order = cls("Order")
        cust = cls("Customer"); cart = cls("Cart"); item = cls("OrderItem")
        pay = cls("Payment"); ship = cls("Shipment")
        gen(prod, cls("DigitalProduct")); gen(prod, cls("PhysicalProduct"))
        assoc(cust, cart, "has"); assoc(cart, prod, "contains")
        assoc(cust, order, "places"); assoc(order, item, "includes")
        assoc(order, pay, "processedBy"); assoc(order, ship, "shippedVia")
        if quality == "bad":  # cyclic dependency anti-pattern
            assoc(pay, order, "refersTo"); assoc(order, pay, "triggers")

    elif domain == "university":
        per = cls("Person"); stu = cls("Student"); fac = cls("Faculty")
        crs = cls("Course"); dep = cls("Department"); enr = cls("Enrollment")
        grd = cls("Grade"); sem = cls("Semester")
        gen(per, stu); gen(per, fac)
        assoc(stu, enr, "enrolls"); assoc(enr, crs, "in")
        assoc(fac, crs, "teaches"); assoc(dep, crs, "offers")
        assoc(enr, grd, "receives"); assoc(sem, crs, "schedules")

    elif domain == "library":
        bk = cls("Book"); mem = cls("Member"); loan2 = cls("Loan")
        auth = cls("Author"); pub = cls("Publisher"); cat2 = cls("Catalog")
        rsv = cls("Reservation"); sec = cls("Section")
        gen(bk, cls("EBook")); gen(bk, cls("PhysicalBook"))
        assoc(mem, loan2, "borrows"); assoc(loan2, bk, "involves")
        assoc(auth, bk, "writes"); assoc(pub, bk, "publishes")
        assoc(cat2, bk, "indexes"); assoc(mem, rsv, "makes")
        if quality == "bad":  # multifaceted abstraction
            assoc(mem, bk, "reads"); assoc(mem, bk, "reviews"); assoc(mem, bk, "rates")

    else:
        # Generic model
        a = cls("Entity"); b = cls("SubEntity"); c = cls("RelatedEntity")
        d = cls("Association"); e = cls("Property")
        gen(a, b); assoc(a, c, "relatesTo"); assoc(c, d, "links"); assoc(d, e, "has")
        if quality == "good":
            f = cls("ExtendedEntity"); gen(a, f); assoc(f, e, "extends")

    return {
        "id": f"model_{model_id}_{domain}",
        "domain": domain,
        "quality": quality,
        "classes": classes,
        "associations": associations,
        "generalizations": generalizations
    }

def generate_dataset(n=40):
    models = []
    for i in range(n):
        domain = DOMAINS[i % len(DOMAINS)]
        quality = "bad" if i % 5 == 0 else "good"
        models.append(make_model(domain, i+1, quality))
    return models

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    models = generate_dataset(40)
    for m in models:
        fname = f"data/{m['id']}.json"
        with open(fname, "w") as f:
            json.dump(m, f, indent=2)
    print(f"Generated {len(models)} models")
