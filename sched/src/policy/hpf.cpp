#include <chrono>
#include <cstdlib>
#include <map>

#include "xsched/utils/xassert.h"
#include "xsched/sched/policy/hpf.h"

using namespace xsched::sched;

namespace
{

int64_t LowPriorityIdleGraceMs()
{
    const char *env = std::getenv("XSCHED_HPF_LOW_PRIORITY_IDLE_MS");
    if (env == nullptr || env[0] == '\0') return 0;
    char *end = nullptr;
    long value = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || value <= 0) return 0;
    return value;
}

} // namespace

void HighestPriorityFirstPolicy::Sched(const Status &status)
{
    const int64_t idle_grace_ms = LowPriorityIdleGraceMs();
    const TimePoint now = std::chrono::system_clock::now();

    // find the running highest priority task of each device
    std::map<XDevice, Priority> running_prio_max;
    std::map<XDevice, bool> high_priority_ready;
    for (auto &status : status.xqueue_status) {
        if (!status.second->ready) continue;
        XQueueHandle handle = status.second->handle;
        Priority priority = GetPriority(handle);
        if (priority > PRIORITY_DEFAULT) {
            high_priority_ready[status.second->device] = true;
        }

        auto prio_it = running_prio_max.find(status.second->device);
        if (prio_it == running_prio_max.end()) {
            running_prio_max[status.second->device] = priority;
        } else if (priority > prio_it->second) {
            prio_it->second = priority;
        }
    }

    // A low-priority queue must not be resumed in the tiny gap between two
    // foreground requests. Start an idle window when no high-priority queue
    // is ready and schedule one reevaluation at the end of that window.
    std::map<XDevice, bool> low_priority_resume_allowed;
    if (idle_grace_ms > 0) {
        for (auto &entry : status.xqueue_status) {
            const XDevice &device = entry.second->device;
            if (high_priority_ready[device]) {
                high_priority_idle_since_.erase(device);
                low_priority_resume_allowed[device] = false;
                continue;
            }

            auto [it, inserted] = high_priority_idle_since_.emplace(device, now);
            TimePoint deadline = it->second + std::chrono::milliseconds(idle_grace_ms);
            bool allowed = now >= deadline;
            low_priority_resume_allowed[device] = allowed;
            if (inserted && !allowed) AddTimer(deadline);
        }
    }

    // suspend all xqueues with lower priority
    // and resume all xqueues with higher priority
    for (auto &status : status.xqueue_status) {
        XQueueHandle handle = status.second->handle;
        Priority priority = GetPriority(handle);

        // get the running highest priority task of the device
        Priority prio_max = PRIORITY_MIN;
        auto prio_it = running_prio_max.find(status.second->device);
        if (prio_it != running_prio_max.end()) prio_max = prio_it->second;

        bool idle_grace_blocks = idle_grace_ms > 0 &&
                                 priority <= PRIORITY_DEFAULT &&
                                 !low_priority_resume_allowed[status.second->device];
        if (priority < prio_max || idle_grace_blocks) {
            this->Suspend(handle);
        } else {
            this->Resume(handle);
        }
    }
}

void HighestPriorityFirstPolicy::RecvHint(std::shared_ptr<const Hint> hint)
{
    if (hint->Type() != kHintTypePriority) return;
    auto h = std::dynamic_pointer_cast<const PriorityHint>(hint);
    XASSERT(h != nullptr, "hint type not match");

    Priority priority = h->Prio();
    if (priority < PRIORITY_MIN) priority = PRIORITY_MIN;
    if (priority > PRIORITY_MAX) priority = PRIORITY_MAX;
    if (priority != h->Prio()) {
        XWARN("priority %d not in range [%d, %d], overide priority for XQueue 0x" FMT_64X " to %d",
              h->Prio(), PRIORITY_MIN, PRIORITY_MAX, h->Handle(), priority);
    }

    XINFO("set priority %d for XQueue 0x" FMT_64X, priority, h->Handle());
    priorities_[h->Handle()] = priority;
}

Priority HighestPriorityFirstPolicy::GetPriority(XQueueHandle handle)
{
    auto it = priorities_.find(handle);
    if (it != priorities_.end()) return it->second;
    // if priority not found, use default priority
    return PRIORITY_DEFAULT;
}
