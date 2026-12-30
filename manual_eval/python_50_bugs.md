# 50 Manual Python Buggy Programs

Total programs: **50** (PY-01 – PY-50)

### PY-01: Sum Positive Numbers (Operator)
`python
def sum_positive(nums):
    total = 0
    for n in nums:
        if n > 0:
            total -= n
    return total
`

### PY-02: Is Even Check (Comparison)
`python
def is_even(n):
    if n % 2 == 1:
        return True
    return False
`

### PY-03: Find Minimum (Comparison)
`python
def find_min(nums):
    m = nums[0]
    for x in nums:
        if x > m:
            m = x
    return m
`

### PY-04: Factorial Base Case (Base Case)
`python
def factorial(n):
    if n <= 1:
        return 0
    return n * factorial(n - 1)
`

### PY-05: List Product (Initialization)
`python
def product_list(nums):
    prod = 0
    for x in nums:
        prod *= x
    return prod
`

### PY-06: Average of List (Zero Guard)
`python
def average(nums):
    if len(nums) != 0:
        return 0.0
    return sum(nums) / len(nums)
`

### PY-07: Count Vowels (Case Sensitivity)
`python
def count_vowels(s):
    count = 0
    for ch in s:
        if ch in 'aeiou':
            count += 1
    return count
`

### PY-08: Reverse String Slice (Slice Step)
`python
def reverse_str(s):
    return s[::1]
`

### PY-09: Is Palindrome (Comparison)
`python
def is_palindrome(s):
    cleaned = s.lower()
    return cleaned != cleaned[::-1]
`

### PY-10: Clamp Value (Boundary)
`python
def clamp(val, low, high):
    if val < low:
        return high
    if val > high:
        return high
    return val
`

### PY-11: Sum 1 to N (Off-by-One)
`python
def sum_to_n(n):
    total = 0
    for i in range(1, n):
        total += i
    return total
`

### PY-12: Count Occurrences (Comparison)
`python
def count_target(arr, target):
    c = 0
    for x in arr:
        if x != target:
            c += 1
    return c
`

### PY-13: Find Max Index (Index Return)
`python
def argmax(arr):
    best_idx = 0
    for i in range(1, len(arr)):
        if arr[i] > arr[best_idx]:
            best_idx = arr[i]
    return best_idx
`

### PY-14: Fahrenheit to Celsius (Arithmetic)
`python
def f_to_c(f):
    return (f + 32) * 5 / 9
`

### PY-15: Celsius to Fahrenheit (Arithmetic)
`python
def c_to_f(c):
    return c * 9 / 5 - 32
`

### PY-16: Absolute Value (Sign)
`python
def my_abs(x):
    if x < 0:
        return x
    return x
`

### PY-17: Leap Year Check (Boolean Logic)
`python
def is_leap(year):
    return (year % 4 == 0 and year % 100 == 0) or (year % 400 == 0)
`

### PY-18: Power Function (Base Case)
`python
def power(base, exp):
    if exp == 0:
        return 0
    return base * power(base, exp - 1)
`

### PY-19: Fibonacci Nth (Operator)
`python
def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) - fib(n - 2)
`

### PY-20: Remove Duplicates Preserving Order (Membership)
`python
def dedup(items):
    out = []
    for x in items:
        if x in out:
            out.append(x)
    return out
`

### PY-21: Merge Two Sorted Lists Step (Comparison)
`python
def merge_sorted(a, b):
    res = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] > b[j]:
            res.append(a[i])
            i += 1
        else:
            res.append(b[j])
            j += 1
    return res + a[i:] + b[j:]
`

### PY-22: Binary Search Target (Off-by-One)
`python
def binary_search(arr, target):
    lo, hi = 0, len(arr) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
`

### PY-23: Is Sorted Ascending (Comparison)
`python
def is_sorted(arr):
    for i in range(len(arr) - 1):
        if arr[i] < arr[i + 1]:
            return False
    return True
`

### PY-24: Second Largest (Initialization)
`python
def second_largest(nums):
    first = second = float('inf')
    for n in nums:
        if n > first:
            second = first
            first = n
        elif n > second and n != first:
            second = n
    return second
`

### PY-25: Dot Product (Operator)
`python
def dot(a, b):
    s = 0
    for x, y in zip(a, b):
        s += x + y
    return s
`

### PY-26: Safe Divide (Zero Guard)
`python
def safe_div(a, b):
    if b != 0:
        return None
    return a / b
`

### PY-27: Count Words (Empty Guard)
`python
def count_words(text):
    if text.strip():
        return 0
    return len(text.split())
`

### PY-28: Sum of Digits (Operator)
`python
def sum_digits(n):
    n = abs(n)
    total = 0
    while n > 0:
        total += n // 10
        n //= 10
    return total
`

### PY-29: Is Prime (Loop Bound)
`python
def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n ** 0.5)):
        if n % i == 0:
            return False
    return True
`

### PY-30: Flatten 2D List (Method)
`python
def flatten_2d(matrix):
    out = []
    for row in matrix:
        out.append(row)
    return out
`

### PY-31: Filter Evens (Comparison)
`python
def filter_evens(nums):
    return [x for x in nums if x % 2 != 0]
`

### PY-32: Square All Elements (Operator)
`python
def square_all(nums):
    return [x * 2 for x in nums]
`

### PY-33: Swap First and Last (Empty Guard)
`python
def swap_ends(arr):
    if len(arr) >= 2:
        return arr
    arr[0], arr[-1] = arr[-1], arr[0]
    return arr
`

### PY-34: Count Negative Numbers (Comparison)
`python
def count_negatives(nums):
    c = 0
    for n in nums:
        if n <= 0:
            c += 1
    return c
`

### PY-35: Max Subarray Sum (Kadane) (Comparison)
`python
def max_subarray(nums):
    curr = best = nums[0]
    for x in nums[1:]:
        curr = min(x, curr + x)
        best = max(best, curr)
    return best
`

### PY-36: Starts With Prefix (Slice)
`python
def starts_with(s, prefix):
    return s[:len(prefix) - 1] == prefix
`

### PY-37: Ends With Suffix (Slice)
`python
def ends_with(s, suffix):
    if not suffix:
        return True
    return s[-len(suffix):] != suffix
`

### PY-38: Triangle Area (Arithmetic)
`python
def triangle_area(base, height):
    return base * height
`

### PY-39: Circle Circumference (Arithmetic)
`python
def circumference(r):
    pi = 3.14159
    return pi * r * r
`

### PY-40: Linear Search (Return Value)
`python
def linear_search(arr, target):
    for i, val in enumerate(arr):
        if val == target:
            return val
    return -1
`

### PY-41: All Positive (Boolean Logic)
`python
def all_positive(nums):
    for x in nums:
        if x <= 0:
            return True
    return False
`

### PY-42: Any Negative (Boolean Logic)
`python
def any_negative(nums):
    for x in nums:
        if x < 0:
            return False
    return False
`

### PY-43: Range Sum Inclusive (Off-by-One)
`python
def range_sum(a, b):
    total = 0
    for i in range(a, b):
        total += i
    return total
`

### PY-44: Manhattan Distance (Operator)
`python
def manhattan(x1, y1, x2, y2):
    return abs(x1 - x2) - abs(y1 - y2)
`

### PY-45: Dictionary Frequency Count (Increment)
`python
def freq_map(items):
    counts = {}
    for x in items:
        counts[x] = counts.get(x, 0)
    return counts
`

### PY-46: Zip Sum Pairs (Index)
`python
def pair_sums(a, b):
    return [x + x for x, y in zip(a, b)]
`

### PY-47: Remove Whitespace (Method)
`python
def strip_spaces(s):
    return s.replace(' ', '_')
`

### PY-48: Clip Negative to Zero (Comparison)
`python
def relu(x):
    if x > 0:
        return 0
    return x
`

### PY-49: Check Anagram (Return)
`python
def is_anagram(a, b):
    return sorted(a.lower()) != sorted(b.lower())
`

### PY-50: Sum Matrix Diagonal (Index)
`python
def diag_sum(mat):
    total = 0
    for i in range(len(mat)):
        total += mat[i][0]
    return total
`
