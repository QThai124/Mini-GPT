"""Connected source versions; filtering must propagate across every linked copy."""


class SourceGroups:
    def __init__(self):
        self.parents = []
        self.first = {}

    def root(self, index):
        while self.parents[index] != index:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def add(self, keys):
        index = len(self.parents)
        self.parents.append(index)
        for key in keys:
            if key is None:
                continue
            previous = self.first.setdefault(key, index)
            a, b = self.root(index), self.root(previous)
            self.parents[max(a, b)] = min(a, b)
        return index

    def groups(self):
        result = {}
        for index in range(len(self.parents)):
            result.setdefault(self.root(index), []).append(index)
        return result
