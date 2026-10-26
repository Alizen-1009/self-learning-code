#include <algorithm>
#include <vector>
using namespace std;

// down[u]：从 u 出发，只向下走一条线的最长交替路径节点数。
int dfs(int u, const vector<int>& color, const vector<vector<int>>& g,
        vector<int>& parent, vector<int>& down) {
    down[u] = 1;
    for (int v : g[u]) {
        if (v == parent[u]) continue;
        parent[v] = u;
        int depth = dfs(v, color, g, parent, down);
        if (color[v] != color[u]) {
            down[u] = max(down[u], depth + 1);
        }
    }
    return down[u];
}

// color、无向树邻接表 g 已给定，节点编号为 0..n-1。
int longestAlternatingPath(const vector<int>& color,
                           const vector<vector<int>>& g) {
    int n = color.size();
    if (n == 0) return 0;
    vector<int> parent(n, -1), down(n);
    dfs(0, color, g, parent, down);  // 先存下所有节点的结果。

    int ans = 1;
    for (int u = 0; u < n; ++u) {
        int first = 0, second = 0;
        for (int v : g[u]) {
            if (v == parent[u] || color[v] == color[u]) continue;
            // down[v] 就是这个儿子向下走一条线的最大长度。
            if (down[v] > first) {
                second = first;
                first = down[v];
            } else {
                second = max(second, down[v]);
            }
        }
        ans = max(ans, first + second + 1);
    }
    return ans;
}
