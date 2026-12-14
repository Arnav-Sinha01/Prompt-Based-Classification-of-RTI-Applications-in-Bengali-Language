"""The 20 central public authorities the router covers, with the citizen-facing topics each one handles.

Chosen from `data/datafile.csv` (monthly RTI receipts per public authority, 2016-2019): these are the 20
central-government authorities that received the most applications, 76.3% of all central receipts.
State governments are left out on purpose: they split by geography, not by topic.

Topics are written the way a citizen describes a problem ("my provident fund withdrawal"), never with the
authority's own name, so a model has to learn the domain instead of string-matching the label.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Authority:
    id: str
    name: str  # exactly as in datafile.csv
    description: str  # used by the zero-shot router
    topics: tuple[str, ...]


AUTHORITIES: tuple[Authority, ...] = (
    Authority(
        "banking",
        "Department of Financial Services (Banking Division)",
        "Public sector banks: savings accounts, loans, ATMs, bank charges and branch services.",
        (
            "my education loan application at a public sector bank",
            "the freezing of my savings bank account",
            "unauthorised ATM withdrawals from my account",
            "interest charged on my home loan",
            "loans written off by public sector banks",
            "the rejection of my Mudra loan",
            "the closing of a bank branch in my village",
            "the minimum balance penalty deducted by the bank",
        ),
    ),
    Authority(
        "telecom",
        "Department of Telecommunications",
        "Mobile networks, SIM cards, landlines, broadband, towers and spectrum.",
        (
            "call drops on my mobile network",
            "the mobile tower installed near my house",
            "my BSNL landline connection",
            "broadband outages in my area",
            "the deactivation of my SIM card",
            "spectrum allocation to private operators",
            "excess billing by MTNL",
            "4G coverage in rural villages",
        ),
    ),
    Authority(
        "railways",
        "Ministry of Railways ( Railway Board)",
        "Trains, tickets and refunds, stations, railway recruitment and railway lines.",
        (
            "the refund of my cancelled train ticket",
            "my waitlisted PNR",
            "the late running of express trains on my route",
            "food served in the pantry car",
            "the Railway Recruitment Board exam results",
            "the overbridge planned at the railway level crossing",
            "cleanliness of the railway station platform",
            "the survey for a new railway line in my district",
        ),
    ),
    Authority(
        "posts",
        "Department of Posts",
        "Post offices: speed post, parcels, money orders, postal savings and India Post Payments Bank.",
        (
            "my undelivered speed post parcel",
            "my post office savings account",
            "the money order sent to my mother",
            "my India Post Payments Bank account",
            "Gramin Dak Sevak recruitment",
            "the maturity amount of my post office recurring deposit",
            "the closure of the sub post office",
            "registered letters lost in transit",
        ),
    ),
    Authority(
        "income_tax",
        "Central Board of Direct Taxes (Income Tax)",
        "Income tax: returns, refunds, PAN, TDS, assessments, notices and tax exemptions.",
        (
            "my income tax refund",
            "the correction of my PAN card",
            "TDS deducted by my employer but not credited",
            "the scrutiny notice sent by the assessing officer",
            "the processing of my income tax return",
            "the 80G exemption certificate of a trust",
            "the penalty for late filing of returns",
            "the tax demand raised against me",
        ),
    ),
    Authority(
        "labour",
        "Ministry of Labour and Employment",
        "Workers: provident fund (EPFO), ESIC, wages, gratuity, pensions and labour inspections.",
        (
            "my provident fund withdrawal",
            "the transfer of my EPF account",
            "treatment at the ESIC hospital",
            "minimum wages for contract workers",
            "gratuity not paid by my former employer",
            "my EPS pension",
            "registration on the e-Shram portal",
            "factory inspections for worker safety",
        ),
    ),
    Authority(
        "home_affairs",
        "Ministry of Home Affairs",
        "Citizenship, OCI, foreigners, central armed police forces, FCRA, disaster relief and freedom fighter pensions.",
        (
            "my application for Indian citizenship",
            "CRPF constable recruitment",
            "the freedom fighter pension of my grandfather",
            "the FCRA registration of an NGO",
            "the registration of foreigners staying in my city",
            "funds released for disaster relief after the floods",
            "the deployment of BSF along the border",
            "my OCI card application",
        ),
    ),
    Authority(
        "personnel",
        "Department of Personnel and Training",
        "Central government jobs: UPSC and SSC recruitment, promotions, IAS cadres, reservation in posts and service rules.",
        (
            "the UPSC civil services examination marks",
            "the promotion of central government employees",
            "the cadre allocation of IAS officers",
            "reservation in central government posts",
            "Staff Selection Commission recruitment",
            "the LTC rules for government servants",
            "vacancies in central government departments",
            "the CBI inquiry against a public servant",
        ),
    ),
    Authority(
        "revenue",
        "Department of Revenue",
        "Financial enforcement: Enforcement Directorate, money laundering, FEMA, benami property and narcotics licensing.",
        (
            "the Enforcement Directorate case against a company",
            "properties attached under the money laundering law",
            "FEMA violations by foreign exchange dealers",
            "benami property proceedings",
            "opium cultivation licences issued to farmers",
            "reports on suspicious transactions filed with the Financial Intelligence Unit",
            "stamp duty on securities transactions",
            "appeals before the tribunal for money laundering cases",
        ),
    ),
    Authority(
        "gst_customs",
        "Central Board of Indirect Taxes and Customs",
        "GST, customs duty, imports and exports clearance, seizures and excise.",
        (
            "my GST refund claim",
            "my GST registration",
            "customs duty charged on my baggage at the airport",
            "goods seized by customs officers",
            "the auction of confiscated goods",
            "import clearance of my shipment",
            "central excise duty on manufactured goods",
            "the mismatch in my GST input tax credit",
        ),
    ),
    Authority(
        "higher_education",
        "Department of Higher Education",
        "Universities and colleges: UGC, AICTE, fellowships, scholarships, degrees and faculty recruitment.",
        (
            "the UGC fellowship for PhD scholars",
            "the affiliation of my university",
            "the post-matric scholarship for college students",
            "faculty recruitment in central universities",
            "fee hikes at the IITs",
            "AICTE approval of an engineering college",
            "the NIRF ranking of universities",
            "the delay in issuing my degree certificate by a central university",
        ),
    ),
    Authority(
        "school_education",
        "Department of School Education and Literacy",
        "Schools: Kendriya and Navodaya Vidyalayas, CBSE, mid-day meals, RTE admissions and school funding.",
        (
            "Kendriya Vidyalaya admissions",
            "the mid-day meal scheme in government schools",
            "the CBSE class 10 re-evaluation",
            "admission to Jawahar Navodaya Vidyalaya",
            "free seats for poor children under the Right to Education Act",
            "teacher vacancies in government schools",
            "the Samagra Shiksha funds for my state",
            "textbooks distributed to primary students",
        ),
    ),
    Authority(
        "health",
        "Department of Health & Family Welfare",
        "Health care: AIIMS and government hospitals, CGHS, Ayushman Bharat, vaccination and medical colleges.",
        (
            "treatment delays at AIIMS",
            "my CGHS card",
            "the Ayushman Bharat health card",
            "the vaccination drive in my district",
            "medical college seats approved by the NMC",
            "the Janani Suraksha Yojana payment",
            "the shortage of doctors at the government hospital",
            "deaths reported during the dengue outbreak",
        ),
    ),
    Authority(
        "petroleum",
        "Ministry of Petroleum and Natural Gas",
        "Cooking gas and fuel: LPG connections and subsidy, cylinders, petrol pumps, CNG and piped gas.",
        (
            "my new LPG connection under the Ujjwala scheme",
            "the LPG subsidy credited to my bank account",
            "the allotment of a petrol pump dealership",
            "the late delivery of my gas cylinder",
            "the piped gas connection to my house",
            "the revision of petrol and diesel prices",
            "the CNG station planned in my town",
            "the kerosene quota for my district",
        ),
    ),
    Authority(
        "defence",
        "Department of Defence",
        "Armed forces: army recruitment, Agniveer, defence land, cantonments, Sainik schools and defence purchases.",
        (
            "the Agniveer recruitment rally",
            "army recruitment results",
            "encroachment on military land",
            "the cantonment board's decision on building permissions",
            "admission to Sainik School",
            "the procurement of fighter aircraft",
            "compensation for land acquired by the army",
            "canteen facilities for armed forces personnel",
        ),
    ),
    Authority(
        "housing_urban",
        "Ministry of Housing and Urban Affairs",
        "Cities: PMAY urban housing, Smart Cities, DDA flats, government quarters, AMRUT and urban sanitation.",
        (
            "my house under PMAY Urban",
            "the Smart City projects in my city",
            "the allotment of a DDA flat",
            "the metro rail project in my city",
            "government quarters maintained by CPWD",
            "water supply projects under AMRUT",
            "public toilets built under Swachh Bharat Urban",
            "the master plan for the national capital",
        ),
    ),
    Authority(
        "external_affairs",
        "Ministry of External Affairs",
        "Passports, visas, embassies, Indians abroad, emigration clearance and document attestation.",
        (
            "my passport application",
            "the visa for my relative",
            "help from the Indian embassy for my son abroad",
            "the apostille attestation of my degree",
            "Indian workers stranded in the Gulf",
            "the emigration clearance for my job abroad",
            "the reissue of my lost passport",
            "the evacuation of Indian students from Ukraine",
        ),
    ),
    Authority(
        "insurance",
        "Department of Financial Services (Insurance Division)",
        "Insurance: LIC policies and claims, public sector general insurers, PMJJBY and PMSBY.",
        (
            "my LIC death claim",
            "the maturity amount of my LIC policy",
            "my motor insurance claim with a public sector insurer",
            "the rejection of my health insurance claim",
            "the PMJJBY claim after my father's death",
            "the accident cover under PM Suraksha Bima Yojana",
            "premiums collected by public sector insurance companies",
            "the delay in settling my fire insurance claim",
        ),
    ),
    Authority(
        "road_transport",
        "Ministry of Road Transport and Highways",
        "National highways, tolls and FASTag, driving licences, vehicle registration and road safety.",
        (
            "potholes on the national highway",
            "charges collected at the toll plaza",
            "a double FASTag deduction",
            "my driving licence renewal",
            "the registration of my new vehicle",
            "compensation for road accident victims",
            "the widening of the national highway near my town",
            "the rules for pollution under control certificates",
        ),
    ),
    Authority(
        "aadhaar",
        "Unique Identification Authority of India",
        "Aadhaar: enrolment, demographic and biometric updates, reprints, authentication and misuse.",
        (
            "the update of my address on Aadhaar",
            "Aadhaar enrolment for my newborn child",
            "biometric authentication failures",
            "the reprint of my Aadhaar card",
            "the misuse of my Aadhaar number",
            "Aadhaar enrolment centres in my block",
            "my rejected Aadhaar update request",
            "the locking of my Aadhaar biometrics",
        ),
    ),
)

LABEL_IDS: tuple[str, ...] = tuple(a.id for a in AUTHORITIES)
BY_ID: dict[str, Authority] = {a.id: a for a in AUTHORITIES}
