#pragma once

#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <unordered_map>

#include "xsched/types.h"
#include "xsched/sched/protocol/hint.h"
#include "xsched/sched/protocol/status.h"

namespace xsched::sched
{

class SchedUMAdmission
{
public:
    using OperateFunc = std::function<void (XQueueHandle)>;
    using AddTimerFunc = std::function<void (std::chrono::system_clock::time_point)>;

    void RecvHint(std::shared_ptr<const Hint> hint);
    void Apply(const Status &status, OperateFunc suspend, AddTimerFunc add_timer);
    void RemoveQueue(XQueueHandle queue);

private:
    bool HasPriority(XQueueHandle queue) const;
    Priority GetPriority(XQueueHandle queue) const;

    std::unordered_map<XQueueHandle, Priority> priorities_;
    std::map<XDevice, std::chrono::system_clock::time_point> foreground_idle_since_;
};

} // namespace xsched::sched
