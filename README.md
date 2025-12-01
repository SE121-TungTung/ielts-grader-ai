---
title: IELTS Grader API
emoji: 🚀
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
app_port: 7860
---

# IELTS Grader AI API

Đây là Backend API chấm điểm IELTS Writing Task 1 và Task 2 sử dụng AI.

## Các tính năng chính:

- **Task 1:** Phân tích biểu đồ (Vision AI) và chấm điểm.
- **Task 2:** Chấm điểm bài luận nghị luận xã hội.
- **Feedback:** Cung cấp nhận xét chi tiết và hướng dẫn sửa lỗi.

## Cách sử dụng

API chạy tại port 7860.
Endpoint chính: `POST /grade`
