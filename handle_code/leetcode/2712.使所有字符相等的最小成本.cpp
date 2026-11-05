/*
 * @lc app=leetcode.cn id=2712 lang=cpp
 *
 * [2712] 使所有字符相等的最小成本
 */

 // @lc code=start
class Solution {
public:
    long long minimumCost(string s) {
        int ans = 0;
        for (int i = 1; i < s.size(); i++) {
            if (s[i] != s[i - 1]) {
                ans += min(i, n - i);
            }
        }
        return ans;
    }
};
// @lc code=end

