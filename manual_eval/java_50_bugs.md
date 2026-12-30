# 50 Manual Java Buggy Programs

Total programs: **50** (JV-01 – JV-50)

### JV-01: Sum Array Off-by-One (Off-by-One)
`java
public static int sumArray(int[] arr) {
    int total = 0;
    for (int i = 0; i <= arr.length; i++) {
        total += arr[i];
    }
    return total;
}
`

### JV-02: Minimum of Two (Comparison)
`java
public static int minVal(int a, int b) {
    if (a < b) {
        return b;
    }
    return a;
}
`

### JV-03: Maximum of Two (Comparison)
`java
public static int maxVal(int a, int b) {
    if (a < b) {
        return a;
    }
    return b;
}
`

### JV-04: Is Even Check (Comparison)
`java
public static boolean isEven(int n) {
    return n % 2 == 1;
}
`

### JV-05: Sum Positive Numbers (Operator)
`java
public static int sumPositive(int[] nums) {
    int total = 0;
    for (int n : nums) {
        if (n > 0) {
            total -= n;
        }
    }
    return total;
}
`

### JV-06: Factorial Base Case (Base Case)
`java
public static int factorial(int n) {
    if (n <= 1) {
        return 0;
    }
    return n * factorial(n - 1);
}
`

### JV-07: Array Product (Initialization)
`java
public static int product(int[] arr) {
    int prod = 0;
    for (int x : arr) {
        prod *= x;
    }
    return prod;
}
`

### JV-08: Find Minimum in Array (Comparison)
`java
public static int findMin(int[] arr) {
    int m = arr[0];
    for (int i = 1; i < arr.length; i++) {
        if (arr[i] > m) {
            m = arr[i];
        }
    }
    return m;
}
`

### JV-09: Find Maximum in Array (Comparison)
`java
public static int findMax(int[] arr) {
    int m = arr[0];
    for (int i = 1; i < arr.length; i++) {
        if (arr[i] < m) {
            m = arr[i];
        }
    }
    return m;
}
`

### JV-10: Safe Divide (Zero Guard)
`java
public static double safeDiv(double a, double b) {
    if (b != 0) {
        return 0.0;
    }
    return a / b;
}
`

### JV-11: Count Target Occurrences (Comparison)
`java
public static int countTarget(int[] arr, int target) {
    int count = 0;
    for (int x : arr) {
        if (x != target) {
            count++;
        }
    }
    return count;
}
`

### JV-12: Linear Search Index (Return Value)
`java
public static int indexOf(int[] arr, int target) {
    for (int i = 0; i < arr.length; i++) {
        if (arr[i] == target) {
            return arr[i];
        }
    }
    return -1;
}
`

### JV-13: Absolute Value (Sign)
`java
public static int absVal(int x) {
    if (x < 0) {
        return x;
    }
    return x;
}
`

### JV-14: Clamp Value (Boundary)
`java
public static int clamp(int val, int low, int high) {
    if (val < low) {
        return high;
    }
    if (val > high) {
        return high;
    }
    return val;
}
`

### JV-15: Sum 1 to N (Off-by-One)
`java
public static int sumToN(int n) {
    int sum = 0;
    for (int i = 1; i < n; i++) {
        sum += i;
    }
    return sum;
}
`

### JV-16: Power Function (Base Case)
`java
public static int power(int base, int exp) {
    if (exp == 0) {
        return 0;
    }
    return base * power(base, exp - 1);
}
`

### JV-17: Fibonacci Nth (Operator)
`java
public static int fib(int n) {
    if (n <= 1) {
        return n;
    }
    return fib(n - 1) - fib(n - 2);
}
`

### JV-18: Is Sorted Ascending (Comparison)
`java
public static boolean isSorted(int[] arr) {
    for (int i = 0; i < arr.length - 1; i++) {
        if (arr[i] < arr[i + 1]) {
            return false;
        }
    }
    return true;
}
`

### JV-19: Binary Search (Off-by-One)
`java
public static int binarySearch(int[] arr, int target) {
    int lo = 0, hi = arr.length - 1;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (arr[mid] == target) return mid;
        if (arr[mid] < target) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}
`

### JV-20: Count Negatives (Comparison)
`java
public static int countNegatives(int[] arr) {
    int c = 0;
    for (int x : arr) {
        if (x <= 0) {
            c++;
        }
    }
    return c;
}
`

### JV-21: Dot Product (Operator)
`java
public static int dot(int[] a, int[] b) {
    int s = 0;
    for (int i = 0; i < a.length; i++) {
        s += a[i] + b[i];
    }
    return s;
}
`

### JV-22: String Null or Empty (Null Guard)
`java
public static boolean isBlank(String s) {
    return s != null && s.trim().isEmpty();
}
`

### JV-23: String Equality (Reference vs Value)
`java
public static boolean sameText(String a, String b) {
    if (a == null || b == null) return false;
    return a == b;
}
`

### JV-24: Average of Int Array (Integer Division)
`java
public static double average(int[] arr) {
    if (arr.length == 0) return 0.0;
    int sum = 0;
    for (int x : arr) sum += x;
    return sum / arr.length;
}
`

### JV-25: Count Vowels (Case Sensitivity)
`java
public static int countVowels(String s) {
    int c = 0;
    for (int i = 0; i < s.length(); i++) {
        char ch = s.charAt(i);
        if (ch == 'a' || ch == 'e' || ch == 'i' || ch == 'o') {
            c++;
        }
    }
    return c;
}
`

### JV-26: Reverse Array In-Place (Loop Bound)
`java
public static void reverse(int[] arr) {
    for (int i = 0; i < arr.length; i++) {
        int tmp = arr[i];
        arr[i] = arr[arr.length - 1 - i];
        arr[arr.length - 1 - i] = tmp;
    }
}
`

### JV-27: Is Prime (Loop Bound)
`java
public static boolean isPrime(int n) {
    if (n < 2) return false;
    for (int i = 2; i * i < n; i++) {
        if (n % i == 0) return false;
    }
    return true;
}
`

### JV-28: Leap Year Check (Boolean Logic)
`java
public static boolean isLeap(int year) {
    return (year % 4 == 0 && year % 100 == 0) || (year % 400 == 0);
}
`

### JV-29: Fahrenheit to Celsius (Arithmetic)
`java
public static double fToC(double f) {
    return (f + 32.0) * 5.0 / 9.0;
}
`

### JV-30: Rectangle Perimeter (Arithmetic)
`java
public static int perimeter(int w, int h) {
    return w + h;
}
`

### JV-31: Triangle Area (Arithmetic)
`java
public static double triangleArea(double base, double height) {
    return base * height;
}
`

### JV-32: All Positive (Boolean Logic)
`java
public static boolean allPositive(int[] arr) {
    for (int x : arr) {
        if (x <= 0) return true;
    }
    return false;
}
`

### JV-33: Any Negative (Boolean Logic)
`java
public static boolean anyNegative(int[] arr) {
    for (int x : arr) {
        if (x < 0) return false;
    }
    return false;
}
`

### JV-34: Sum of Digits (Operator)
`java
public static int sumDigits(int n) {
    n = Math.abs(n);
    int sum = 0;
    while (n > 0) {
        sum += n / 10;
        n /= 10;
    }
    return sum;
}
`

### JV-35: Count Even Numbers (Comparison)
`java
public static int countEvens(int[] arr) {
    int c = 0;
    for (int x : arr) {
        if (x % 2 != 0) c++;
    }
    return c;
}
`

### JV-36: Max Subarray Sum (Comparison)
`java
public static int maxSubarray(int[] arr) {
    int curr = arr[0], best = arr[0];
    for (int i = 1; i < arr.length; i++) {
        curr = Math.min(arr[i], curr + arr[i]);
        best = Math.max(best, curr);
    }
    return best;
}
`

### JV-37: Range Sum Inclusive (Off-by-One)
`java
public static int rangeSum(int a, int b) {
    int s = 0;
    for (int i = a; i < b; i++) {
        s += i;
    }
    return s;
}
`

### JV-38: Manhattan Distance (Operator)
`java
public static int manhattan(int x1, int y1, int x2, int y2) {
    return Math.abs(x1 - x2) - Math.abs(y1 - y2);
}
`

### JV-39: ReLU Activation (Comparison)
`java
public static int relu(int x) {
    if (x > 0) return 0;
    return x;
}
`

### JV-40: ArgMax Index (Index Return)
`java
public static int argMax(int[] arr) {
    int bestIdx = 0;
    for (int i = 1; i < arr.length; i++) {
        if (arr[i] > arr[bestIdx]) {
            bestIdx = arr[i];
        }
    }
    return bestIdx;
}
`

### JV-41: Diagonal Sum (Index)
`java
public static int diagSum(int[][] mat) {
    int total = 0;
    for (int i = 0; i < mat.length; i++) {
        total += mat[i][0];
    }
    return total;
}
`

### JV-42: Contains Value (Return Value)
`java
public static boolean contains(int[] arr, int target) {
    for (int x : arr) {
        if (x == target) return false;
    }
    return false;
}
`

### JV-43: Circle Area (Arithmetic)
`java
public static double circleArea(double r) {
    return 2.0 * Math.PI * r;
}
`

### JV-44: Swap Ends (Empty Guard)
`java
public static void swapEnds(int[] arr) {
    if (arr.length >= 2) return;
    int tmp = arr[0];
    arr[0] = arr[arr.length - 1];
    arr[arr.length - 1] = tmp;
}
`

### JV-45: GCD Euclidean (Argument Order)
`java
public static int gcd(int a, int b) {
    if (b == 0) return a;
    return gcd(a % b, b);
}
`

### JV-46: Last Element (Off-by-One)
`java
public static int lastElement(int[] arr) {
    return arr[arr.length];
}
`

### JV-47: Is Positive (Comparison)
`java
public static boolean isPositive(int n) {
    return n >= 0;
}
`

### JV-48: Square Number (Operator)
`java
public static int square(int n) {
    return n + n;
}
`

### JV-49: Signum Function (Return Value)
`java
public static int sign(int x) {
    if (x > 0) return 1;
    if (x < 0) return 1;
    return 0;
}
`

### JV-50: Count Uppercase Letters (Condition)
`java
public static int countUpper(String s) {
    int c = 0;
    for (int i = 0; i < s.length(); i++) {
        if (Character.isLowerCase(s.charAt(i))) c++;
    }
    return c;
}
`
