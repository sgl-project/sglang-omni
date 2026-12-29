package meeting

import "math"

// Return one-based profile indices, or zero for a new speaker. MOSS may
// split even a five-person meeting into more than eight local labels.
// Rectangular Hungarian assignment has no bit-mask limit. Dummy columns
// let any row decline a match without taking a profile from a better fit.
func assignVoices(local, sums []voiceVector, blocked [][]bool) []int {
	const threshold = 0.60
	n, m := len(local), len(sums)
	ids := make([]int, n)
	if m == 0 {
		return ids
	}
	costs := make([][]float64, n)
	for i := range local {
		costs[i] = make([]float64, m)
	}
	for j, center := range sums {
		if !center.normalize() {
			continue
		}
		for i, v := range local {
			if blocked != nil && blocked[i][j] {
				continue
			}
			costs[i][j] = min(0, threshold-voiceSimilarity(v, center))
		}
	}
	// Column zero roots the alternating path. All other indices are one-based.
	cols := m + n
	u, v := make([]float64, n+1), make([]float64, cols+1)
	owner, prev := make([]int, cols+1), make([]int, cols+1)
	slack, used := make([]float64, cols+1), make([]bool, cols+1)
	for row := 1; row <= n; row++ {
		owner[0] = row
		clear(used)
		for j := range slack {
			slack[j] = math.Inf(1)
		}
		col := 0
		for owner[col] != 0 {
			used[col] = true
			i := owner[col]
			next, delta := 0, math.Inf(1)
			for j := 1; j <= cols; j++ {
				if used[j] {
					continue
				}
				cost := 0.0
				if j <= m {
					cost = costs[i-1][j-1]
				}
				reduced := cost - u[i] - v[j]
				if reduced < slack[j] {
					slack[j], prev[j] = reduced, col
				}
				if slack[j] < delta {
					next, delta = j, slack[j]
				}
			}
			for j := 0; j <= cols; j++ {
				if used[j] {
					u[owner[j]] += delta
					v[j] -= delta
				} else {
					slack[j] -= delta
				}
			}
			col = next
		}
		for col != 0 {
			owner[col] = owner[prev[col]]
			col = prev[col]
		}
	}
	for j := 1; j <= m; j++ {
		if i := owner[j]; i != 0 && costs[i-1][j-1] < 0 {
			ids[i-1] = j
		}
	}
	return ids
}
