#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>

/**
 * @file time_step.hpp
 * @brief 自适应时间步长推进器：精确对齐事件时刻，支持增量拒步后的缩步重试。
 */
namespace softwall {
/// 记录当前已接受步数、总尝试次数、当前物理时刻与下一试算步长。
struct StepCursor {
    int accepted, attempts;
    double time, next_dt;
};

// Land exactly on a load or output event; retry from the last committed time.
template<class Attempt,class Cutback>
double advance_to_event(StepCursor& cursor, double event_time, double min_dt,
                        int max_attempts, Attempt attempt,Cutback cutback) {
    if (!(event_time > cursor.time && cursor.next_dt > 0 && min_dt > 0 && max_attempts > 0))
        throw std::invalid_argument("Invalid increment or event");
    const double remaining = event_time - cursor.time;
    double dt = std::min(cursor.next_dt, remaining);
    for (int i = 0; i < max_attempts; ++i) {
        double end = cursor.time + dt;
        if (std::nextafter(end,event_time)==event_time) {
            end = event_time;
            dt = remaining;
        }
        ++cursor.attempts;
        if (attempt(end, dt)) {
            cursor.time = end;
            cursor.next_dt = dt;
            ++cursor.accepted;
            return dt;
        }
        dt *= cutback();
        if (dt < min_dt) break;
    }
    throw std::runtime_error("Rejected increment reached the step size or attempt limit");
}
template<class Attempt>
double advance_to_event(StepCursor& cursor,double event,double min_dt,int max_attempts,Attempt attempt) {
    return advance_to_event(cursor,event,min_dt,max_attempts,attempt,[]{return .5;});
}
}

