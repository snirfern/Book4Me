from abc import ABC, abstractmethod


class BaseDataPreparation(ABC):
    """
    The steps that get any data ready for a model.

    Every data source needs the same steps, but does each one in its own way.
    Each source fills in the steps below, and `prepare_data` runs them in
    order, the same way for all of them.
      - load_records:  get the data, as it is
      - clean_records: fix the records and drop the ones that cannot be used
      - build_records: change the records into the form the model needs
      - build_dataset: turn the records into examples for a model
      - prepare_data:  run all the steps (already written here)
    """

    @abstractmethod
    def load_records(self):
        """Gets the data and returns it as a list of records."""

    @abstractmethod
    def clean_records(self, records):
        """Returns the records that can be used, fixed."""

    @abstractmethod
    def build_records(self, records):
        """Returns new records in the form the model needs. The given records are not changed."""

    @abstractmethod
    def build_dataset(self, records):
        """Returns a list of examples, one for every usable record."""

    def prepare_data(self):
        """Runs all the steps in order. Returns the built records and the examples."""
        records = self.build_records(self.clean_records(self.load_records()))
        examples = self.build_dataset(records)
        print("Data preparation completed")
        return records, examples
