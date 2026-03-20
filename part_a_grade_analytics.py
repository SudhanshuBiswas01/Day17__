import numpy as np

rng = np.random.default_rng(2026)
grades = rng.integers(0, 101, size=(200, 8))

per_student_avg = grades.mean(axis=1)
per_course_avg = grades.mean(axis=0)
overall_mean = grades.mean()
overall_std = grades.std()
overall_min = grades.min()
overall_max = grades.max()

print("Per-course averages (before curve):", np.round(per_course_avg, 1))
print(f"Overall stats -> Mean: {overall_mean:.2f}, Std: {overall_std:.2f}, Min: {overall_min}, Max: {overall_max}")

needs_curve = per_course_avg < 50
curved_grades = grades.copy().astype(float)
curved_grades[:, needs_curve] += 10
curved_grades = np.clip(curved_grades, 0, 100)

course_indices = np.where(needs_curve)[0]
print("Courses getting +10 curve:", course_indices.tolist())

curved_student_avg = curved_grades.mean(axis=1)

letter_grades = np.where(curved_grades >= 90, 'A',
               np.where(curved_grades >= 80, 'B',
               np.where(curved_grades >= 70, 'C',
               np.where(curved_grades >= 60, 'D', 'F'))))

top10_indices = np.argsort(curved_student_avg)[-10:][::-1]
print("Top 10 student indices (by overall average):", top10_indices.tolist())
print("Top 10 student averages:", np.round(curved_student_avg[top10_indices], 2))

passed_all = np.all(curved_grades >= 60, axis=1)
num_passed = passed_all.sum()
print(f"Students passing all courses: {num_passed} out of 200")
