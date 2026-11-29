import math

def exp(nums):
    overflow = False
    exp_nums = []
    try:
        exp_nums = [math.exp(num) for num in nums]
    except:
        overflow = True
    return exp_nums , overflow

def compare_softmax(scores: list) -> dict:
    n = len(scores)
    naive = []
    maxi1 = max(scores)
    nums , overflow = exp(scores)
    if not overflow:
        summ = sum(nums) 
        for i in range(n):
            naive.append(round(math.exp(scores[i])/summ,6))
    else:
        naive = [math.nan for i in range(n)]
    scores = [scores[i]-maxi1 for i in range(n)]
    nums , overflow = exp(scores)
    summ = sum(nums) 
    maxi2   = max(scores) 
    stable = []
    for i in range(n):
        stable.append(round(math.exp(scores[i])/summ,6))

    max_abs_diff = round(
            max(abs(a - b) for a, b in zip(naive, stable)),
            6,
        )

    return {
        "naive": naive,
        "stable": stable,
        "max_abs_diff": max_abs_diff

    }