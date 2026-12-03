
import csv
from pathlib import Path

from scipy.stats import wilcoxon


# ==========================================
# EXPERIMENTAL DATA
# Final fitness values from 10 independent runs
# ==========================================

DATA = {
    "Sphere": {
        "PSO": [
            0.2215584757, 0.4755076470, 0.4867043831,
            0.1291288275, 0.3569755696, 0.4470401014,
            0.0604911499, 0.1041255630, 0.2949971529,
            0.1476550493
        ],
        "Hybrid": [
            16.3704027015, 14.3727324990, 14.9791578829,
            13.0827863727, 14.7128333690, 16.4993516181,
            13.8623576000, 9.5623572902, 17.8184210203,
            16.3314893992
        ],
        "AH": [
            3.0030084573, 2.4221129735, 2.8818636319,
            3.3117231036, 2.5423675700, 3.6777679478,
            4.0798695549, 3.7808436391, 3.6934450595,
            3.0252171349
        ]
    },

    "Rastrigin": {
        "PSO": [
            69.2703942917, 44.6009788886, 86.2224537896,
            49.9338149521, 70.0683332440, 51.8516553103,
            35.9243280956, 70.8700437067, 39.5090878257,
            45.0109223078
        ],
        "Hybrid": [
            94.8952902097, 83.0056255476, 74.9305173197,
            63.3835926881, 83.6833491483, 97.2440009169,
            44.7872264783, 93.7569500652, 50.5925303628,
            80.9661571720
        ],
        "AH": [
            28.4585371740, 34.3921203829, 39.0895320910,
            24.3672454047, 18.4665388026, 15.6998910454,
            31.5292895158, 40.1826945932, 43.1429480433,
            37.1904525683
        ]
    },

    "Ackley": {
        "PSO": [
            1.3573469826, 1.5053717299, 0.6678121215,
            1.5085995128, 1.0917686959, 1.4165518123,
            0.2082180568, 0.4146262456, 0.1057380064,
            0.2360173068
        ],
        "Hybrid": [
            2.2249298953, 2.2605791819, 2.2152963616,
            2.3292309968, 2.1828854729, 2.1834818934,
            2.1428749601, 2.1840765051, 2.2350900126,
            2.2170777543
        ],
        "AH": [
            1.0582194375, 0.8386538831, 0.7608363733,
            1.0156029446, 0.8181434275, 1.0097362715,
            0.9484226595, 0.9697371455, 1.0470377598,
            1.0757921064
        ]
    },

    "Rosenbrock": {
        "PSO": [
            149.6735454168, 38.7440323187, 162.5714667609,
            262.6195008656, 145.9142680326, 36.3157372683,
            79.5880569852, 103.2303348682, 112.3488041954,
            90038.1531275660
        ],
        "Hybrid": [
            255.8396205863, 280.8424783124, 279.2471930139,
            159.6241699277, 165.7522417562, 194.5965377349,
            218.6415438253, 172.6277511466, 170.3932744018,
            178.2404181872
        ],
        "AH": [
            81.1183600702, 53.3960254605, 84.9588156236,
            222.3641596344, 101.7973094694, 102.5969920447,
            64.6832320851, 50.6684319862, 99.5593803334,
            59.1303387986
        ]
    },

    "Griewank": {
        "PSO": [
            0.2542247976, 0.4858812122, 0.8540374542,
            0.2657445004, 0.4898742095, 0.6857992706,
            0.0980249406, 0.2364282532, 0.3617862784,
            0.1637775502
        ],
        "Hybrid": [
            1.1473339948, 1.1293545776, 1.1348124183,
            1.1177405507, 1.1324155004, 1.1484941824,
            1.1247612091, 1.0860612156, 1.1603657967,
            1.1469817891
        ],
        "AH": [
            1.0326347188, 1.0308130080, 1.0143666433,
            1.0306137051, 1.0206528420, 1.0110822772,
            1.0232602992, 1.0369517267, 1.0308184545,
            1.0275311091
        ]
    }
}


# ==========================================
# HOLM CORRECTION
# ==========================================

def holm_correction(p_values):

    count = len(p_values)

    order = sorted(
        range(count),
        key=lambda i: p_values[i]
    )

    adjusted = [0.0] * count
    running_max = 0.0

    for rank, index in enumerate(order):

        value = (count - rank) * p_values[index]

        running_max = max(running_max, value)

        adjusted[index] = min(1.0, running_max)

    return adjusted


# ==========================================
# WILCOXON TESTS
# ==========================================

def run_tests():

    results = []

    for function_name, function_data in DATA.items():

        ah_values = function_data["AH"]

        for comparison in ["Hybrid", "PSO"]:

            other_values = function_data[comparison]

            statistic, p_value = wilcoxon(
                ah_values,
                other_values,
                alternative="two-sided",
                method="auto"
            )

            wins = sum(
                a < b
                for a, b in zip(ah_values, other_values)
            )

            losses = sum(
                a > b
                for a, b in zip(ah_values, other_values)
            )

            results.append({
                "Function": function_name,
                "Comparison": f"AH vs {comparison}",
                "Wins": wins,
                "Losses": losses,
                "W": float(statistic),
                "P_Value": float(p_value)
            })

    # Apply Holm correction to all 10 tests
    p_values = [
        result["P_Value"]
        for result in results
    ]

    adjusted_values = holm_correction(p_values)

    for result, adjusted in zip(results, adjusted_values):

        result["Adjusted_P"] = adjusted

        result["Significant"] = (
            adjusted < 0.05
        )

    return results


# ==========================================
# SAVE RESULTS
# ==========================================

def main():

    results = run_tests()

    root = Path(__file__).resolve().parent.parent

    output_path = (
        root
        / "results"
        / "tables"
        / "wilcoxon_results.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "Function",
        "Comparison",
        "Wins",
        "Losses",
        "W",
        "P_Value",
        "Adjusted_P",
        "Significant"
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print("=" * 75)
    print("WILCOXON SIGNED-RANK TEST")
    print("=" * 75)

    for result in results:

        status = (
            "SIGNIFICANT"
            if result["Significant"]
            else "NOT SIGNIFICANT"
        )

        print(
            f"{result['Function']:12} | "
            f"{result['Comparison']:15} | "
            f"W={result['W']:6.2f} | "
            f"p={result['P_Value']:.6f} | "
            f"Holm={result['Adjusted_P']:.6f} | "
            f"{status}"
        )

    print("\nResults saved to:")
    print(output_path)


if __name__ == "__main__":
    main()
