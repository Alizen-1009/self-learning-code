#include <string>
#include <vector>
using namespace std;

// 非负大整数乘法：a、b 是非空数字字符串，允许前导零。
// 例如 multiply("123", "45") 返回 "5535"。
// 时间 O(n*m)，空间 O(n+m)。
string multiply(const string& a, const string& b) {
    int n = a.size(), m = b.size();
    vector<int> res(n + m, 0);

    // 模拟竖式乘法，从个位开始相乘并进位。
    for (int i = n - 1; i >= 0; --i) {
        for (int j = m - 1; j >= 0; --j) {
            int sum = res[i + j + 1] + (a[i] - '0') * (b[j] - '0');
            res[i + j + 1] = sum % 10;  // 当前位
            res[i + j] += sum / 10;     // 向前一位进位
        }
    }

    string ans;
    for (int digit : res) {
        if (ans.empty() && digit == 0) continue;  // 跳过前导零
        ans += char('0' + digit);
    }
    return ans.empty() ? "0" : ans;
}
